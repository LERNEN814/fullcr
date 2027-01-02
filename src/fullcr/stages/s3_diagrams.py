from __future__ import annotations

import html as html_mod
import json
import re
import subprocess
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import vtracer

from fullcr.config import FullCRConfig
from fullcr.flash_client import FlashClientProtocol
from fullcr.schema import Block, FigureAsset, FigureLabel, PageIR
from fullcr.stages.s1_restore import imread_unicode, imwrite_unicode

_L2_PHOTO_KW = re.compile(r"(实物|照片|实拍|显微|外观|摄影|实验台|装置图)")
_L3_SCHEMATIC_KW = re.compile(
    r"(电路|原理|传输线|光路|受力|框图|流程|示意图|结构图|曲线|波形|拓扑|模型|算法|状态机|矢量|等效|回路|网络)"
)
_WHITE_FILL_PATH_RE = re.compile(
    r'<path[^>]*fill="#(?:[fFeE]{6}|[fF]{3})"[^>]*/?>',
    re.IGNORECASE,
)


def _crop_norm(img: np.ndarray, bbox_norm: tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    x0 = max(0, min(w - 1, round(bbox_norm[0] * w)))
    y0 = max(0, min(h - 1, round(bbox_norm[1] * h)))
    x1 = max(x0 + 1, min(w, round(bbox_norm[2] * w)))
    y1 = max(y0 + 1, min(h, round(bbox_norm[3] * h)))
    return img[y0:y1, x0:x1].copy()


def classify_figure_heuristic(
    clean_crop: np.ndarray,
    orig_crop: np.ndarray,
    caption: str = "",
) -> Literal["L3_candidate", "L2_photo", "L2_lineart"]:
    """Classify a figure crop into L3 codeable schematic vs L2 photo vs L2 lineart."""
    if caption and _L2_PHOTO_KW.search(caption):
        return "L2_photo"

    hsv = cv2.cvtColor(orig_crop, cv2.COLOR_BGR2HSV)
    mean_sat = float(hsv[:, :, 1].mean())
    gray = cv2.cvtColor(orig_crop, cv2.COLOR_BGR2GRAY)
    # Continuous-tone photos have high mid-tone density and/or rich color saturation
    midtone_ratio = float(((gray > 50) & (gray < 200)).mean())
    if mean_sat > 38.0 and midtone_ratio > 0.30:
        return "L2_photo"
    if midtone_ratio > 0.55 and not _L3_SCHEMATIC_KW.search(caption):
        return "L2_photo"

    if caption and _L3_SCHEMATIC_KW.search(caption):
        return "L3_candidate"
    return "L3_candidate" if midtone_ratio < 0.25 else "L2_lineart"


def compile_l3_preview(
    code: str,
    fmt: Literal["cetz", "svg"],
    out_dir: Path,
    stem: str,
    typst_bin: str = "typst",
) -> tuple[bool, Path | None, str]:
    """Compile an L3 CeTZ or SVG snippet via Typst to a standalone preview PNG."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    typ_path = out_dir / f"{stem}_preview.typ"
    png_path = out_dir / f"{stem}_preview.png"

    if fmt == "svg":
        stripped = code.strip()
        if "<svg" not in stripped or "</svg>" not in stripped:
            return False, None, "Invalid SVG markup: missing <svg>...</svg> root"
        svg_path = out_dir / f"{stem}.svg"
        svg_path.write_text(stripped, encoding="utf-8")
        typ_src = (
            '#set page(width: auto, height: auto, margin: 4pt, fill: white)\n'
            f'#image("{svg_path.name}")\n'
        )
    else:
        imports = ['#import "@preview/cetz:0.3.4"']
        if re.search(r"(?:\bzap\.|@preview/zap)", code):
            imports.append('#import "@preview/zap:0.6.0"')
        header = "\n".join(imports) if "#import" not in code else ""
        typ_src = (
            f"{header}\n"
            "#set page(width: auto, height: auto, margin: 4pt, fill: white)\n"
            f"{code}\n"
        )

    typ_path.write_text(typ_src, encoding="utf-8")
    try:
        proc = subprocess.run(
            [typst_bin, "compile", "--format", "png", "--ppi", "200", str(typ_path), str(png_path)],
            cwd=str(out_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, None, "typst compile timed out after 60s"
    if proc.returncode != 0 or not png_path.exists():
        err = ((proc.stderr or "") or (proc.stdout or "") or "typst compile failed").strip()
        return False, None, err[:800]
    return True, png_path, ""


def _strip_white_bg_and_inject_labels(
    svg_text: str,
    width: int,
    height: int,
    labels: list[FigureLabel],
) -> str:
    cleaned = _WHITE_FILL_PATH_RE.sub("", svg_text)
    if not labels:
        return cleaned
    text_nodes: list[str] = []
    for lbl in labels:
        x0, y0, x1, y1 = lbl.bbox_rel
        cx = ((x0 + x1) * 0.5) * width
        cy = ((y0 + y1) * 0.5) * height
        font_px = max(10.0, min(28.0, (y1 - y0) * height * 0.85))
        escaped = html_mod.escape(lbl.text)
        text_nodes.append(
            f'<text x="{cx:.1f}" y="{cy:.1f}" font-family="serif" font-size="{font_px:.1f}" '
            f'text-anchor="middle" dominant-baseline="central" fill="#000000">{escaped}</text>'
        )
    overlay = "\n".join(text_nodes)
    idx = cleaned.rfind("</svg>")
    if idx != -1:
        return cleaned[:idx] + "\n" + overlay + "\n</svg>"
    return cleaned


def process_l2_figure(
    clean_crop: np.ndarray,
    orig_crop: np.ndarray,
    is_photo: bool,
    in_figure_spans: list[FigureLabel],
    out_dir: Path,
    block_id: str,
    fallback_reason: str | None = None,
) -> FigureAsset:
    """Produce an L2 clean asset: color-intact raster PNG for photos, or transparent text-separated VTracer SVG for lineart."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_photo:
        out_png = out_dir / f"{block_id}_l2.png"
        imwrite_unicode(out_png, orig_crop)
        return FigureAsset(
            block_id=block_id,
            route="L2_raster",
            asset_path=str(out_png),
            in_figure_labels=list(in_figure_spans),
            fallback_reason=fallback_reason,
        )

    # Clean-plate pure white background + text-separated binary VTracer SVG
    gray = cv2.cvtColor(clean_crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    # Upscale small schematic crops (<700px wide) 2x bicubic so thin lines & tiny labels trace cleanly
    if w < 700:
        scale = 2 if w >= 300 else 3
        gray = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        h, w = gray.shape[:2]
    # Lift paper background cleanly to pure white while keeping dark strokes sharp
    binary_input = np.where(gray >= 205, 255, gray).astype(np.uint8)
    # Mask known in-figure text spans before tracing so text is injected cleanly as SVG <text>
    for lbl in in_figure_spans:
        rx0, ry0, rx1, ry1 = lbl.bbox_rel
        px0, py0 = max(0, int(rx0 * w)), max(0, int(ry0 * h))
        px1, py1 = min(w, int(rx1 * w)), min(h, int(ry1 * h))
        if px1 > px0 and py1 > py0:
            binary_input[py0:py1, px0:px1] = 255

    tmp_png = out_dir / f"{block_id}_l2_src.png"
    out_svg = out_dir / f"{block_id}_l2.svg"
    imwrite_unicode(tmp_png, cv2.cvtColor(binary_input, cv2.COLOR_GRAY2BGR))

    if hasattr(vtracer, "convert_file") and hasattr(vtracer, "Config"):
        try:
            vt_cfg = vtracer.Config(
                clustering="binary",
                hierarchical="stacked",
                mode="spline",
                filter_speckle=2,
                corner_threshold=45,
                length_threshold=2.0,
            )
        except (TypeError, ValueError):
            vt_cfg = vtracer.Config(
                hierarchical="stacked",
                mode="spline",
                filter_speckle=2,
            )
        vtracer.convert_file(str(tmp_png), str(out_svg), config=vt_cfg)
    else:
        vtracer.convert_image_to_svg_py(
            str(tmp_png),
            str(out_svg),
            colormode="binary",
            hierarchical="stacked",
            mode="spline",
            filter_speckle=2,
        )
    svg_text = out_svg.read_text(encoding="utf-8")
    svg_text = _strip_white_bg_and_inject_labels(svg_text, w, h, in_figure_spans)
    out_svg.write_text(svg_text, encoding="utf-8")

    return FigureAsset(
        block_id=block_id,
        route="L2_svg",
        asset_path=str(out_svg),
        in_figure_labels=list(in_figure_spans),
        fallback_reason=fallback_reason,
    )


def _compute_edge_overlap(clean_crop: np.ndarray, rendered_png_path: Path) -> float:
    rendered = imread_unicode(rendered_png_path)
    g1 = cv2.cvtColor(clean_crop, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(rendered, cv2.COLOR_BGR2GRAY)
    g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]), interpolation=cv2.INTER_AREA)
    e1 = cv2.Canny(g1, 60, 150) > 0
    e2 = cv2.Canny(g2, 60, 150) > 0
    if not e1.any() or not e2.any():
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    d1 = cv2.dilate(e1.astype(np.uint8), k) > 0
    d2 = cv2.dilate(e2.astype(np.uint8), k) > 0
    inter = float((d1 & d2).sum())
    union = float((d1 | d2).sum())
    return inter / max(union, 1.0)


_L3_SYNTH_SYSTEM = (
    "你是严谨的理工科教材矢量插图重建专家。输入两张图：第1张是去底洁净图，第2张是保留笔迹的原始展平图。"
    "规则：1) 严格忽略任何学生手写箭头/涂鸦和裁剪边缘露出的无关正文残字，仅还原印刷原图；"
    "2) 黑白印刷风格（黑线、透明底或纯白底）；"
    "3) 若属于电路图、物理示意图、框图、流程图、坐标系图，请优先输出纯净独立的 SVG（route='L3_svg'）"
    "或 Typst CeTZ 代码（route='L3_cetz'）。绘制前务必逐一核对每个电流/力/坐标箭头的精确朝向（上/下/左/右，"
    "严禁画反！）、每个电压 +/- 极性、空心/实心节点圆圈、虚线与实线分段、以及所有字母与上下标/相量点；"
    "当原图局部印刷偏淡导致数字下标（如 1 与 2）模糊时，请结合周围正文上下文核对正确下标，但严禁把正文段落文字画进图内；"
    "若用 SVG <circle> 在斜体字母（如 I、U）上方绘制相量点号，请将圆点圆心对准字母顶部正上方（斜体顶部略偏右约 0.15em）；"
    "4) 若为实物照片或带复杂光影难以代码化的插画返回 route='L2_photo'，复杂线稿返回 route='L2'。"
    '严格返回 JSON：{"route": "L3_svg"|"L3_cetz"|"L2"|"L2_photo", "code": "..."}'
)

_L3_VERIFY_SYSTEM = (
    "你是极其严苛的理工科插图视觉复核专家（verify）。对比第1张原书去底图与第2张 L3 渲染图。"
    "你必须先逐一枚举两张图中所有关键方向性图元（每一个电流箭头或力箭头的方向：向上/向下/向左/向右；"
    "每一对 +/- 极性位置；坐标轴箭头方向与原点；节点圆圈与元件标号及下标），然后再逐项比对！"
    "只要有任意一个箭头方向画反、极性颠倒、标号/下标错漏（结合周围正文上下文核对模糊下标）、或误画入学生笔迹，就必须判 pass=false 并精确写出错误项及正确方向。"
    '严格返回 JSON：{"orig_elements": ["..."], "rendered_elements": ["..."], "issues": ["..."], "pass": true|false}'
)


def _collect_surrounding_context(page_ir: PageIR, figure_block: Block, max_chars: int = 500) -> str:
    """Gather concise surrounding prose/equations near figure_block to disambiguate faded diagram symbols."""
    candidates: list[tuple[int, int, str]] = []
    fy0, fy1 = figure_block.bbox_norm[1], figure_block.bbox_norm[3]
    f_order = figure_block.reading_order

    for b in page_ir.blocks:
        if b.id == figure_block.id or b.id == figure_block.caption_block_id:
            continue
        if b.type not in {"paragraph", "display_math", "title"}:
            continue
        txt = (b.latex or b.content or "").strip()
        if not txt:
            continue
        # Prioritize blocks overlapping vertically with the figure (side-by-side prose), then closest reading_order
        y_overlap = min(b.bbox_norm[3], fy1) - max(b.bbox_norm[1], fy0) > -0.04
        order_dist = abs(b.reading_order - f_order)
        if y_overlap or order_dist <= 3:
            priority = 0 if y_overlap else 1
            candidates.append((priority, order_dist, txt))

    candidates.sort(key=lambda item: (item[0], item[1]))
    parts: list[str] = []
    total = 0
    for _, _, txt in candidates[:4]:
        if total + len(txt) > max_chars:
            rem = max_chars - total
            if rem > 20:
                parts.append(txt[:rem].rstrip() + "…")
            break
        parts.append(txt)
        total += len(txt) + 1
    return "\n".join(parts)


def run_stage3(
    page_ir: PageIR,
    clean_page_path: Path,
    dewarped_orig_path: Path,
    workdir: Path,
    config: FullCRConfig,
    flash_client: FlashClientProtocol | None,
) -> dict[str, FigureAsset]:
    """Resolve every figure and pseudocode block into an L3 vector or L2 clean asset."""
    fig_dir = workdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    clean_page = imread_unicode(clean_page_path)
    orig_page = imread_unicode(dewarped_orig_path)

    block_by_id: dict[str, Block] = {b.id: b for b in page_ir.blocks}
    resolved: dict[str, FigureAsset] = {}

    for block in page_ir.blocks:
        if block.type == "pseudocode":
            resolved[block.id] = FigureAsset(
                block_id=block.id,
                route="L3_pseudocode",
                code=block.content,
            )
            continue

        if block.type != "figure":
            continue

        caption = ""
        if block.caption_block_id and block.caption_block_id in block_by_id:
            caption = block_by_id[block.caption_block_id].content

        clean_crop = _crop_norm(clean_page, block.bbox_norm)
        orig_crop = _crop_norm(orig_page, block.bbox_norm)
        clean_crop_path = fig_dir / f"{block.id}_clean.png"
        orig_crop_path = fig_dir / f"{block.id}_orig.png"
        imwrite_unicode(clean_crop_path, clean_crop)
        imwrite_unicode(orig_crop_path, orig_crop)

        kind = classify_figure_heuristic(clean_crop, orig_crop, caption)

        if config.offline or flash_client is None or kind != "L3_candidate":
            resolved[block.id] = process_l2_figure(
                clean_crop=clean_crop,
                orig_crop=orig_crop,
                is_photo=(kind == "L2_photo"),
                in_figure_spans=block.in_figure_spans,
                out_dir=fig_dir,
                block_id=block.id,
            )
            continue

        # L3 synthesis + compile + Flash visual-diff verification loop
        surrounding_ctx = _collect_surrounding_context(page_ir, block)
        feedback = ""
        last_reason = "L3 synthesis did not converge"
        fallback_is_photo = False
        success_asset: FigureAsset | None = None

        for attempt in range(config.max_l3_retries + 1):
            user_prompt = (
                f"图注：{caption or '（无）'}\n"
                f"图内已知标号提示：{[s.text for s in block.in_figure_spans]}\n"
                f"尺寸比例：{clean_crop.shape[1]}x{clean_crop.shape[0]}\n"
            )
            if surrounding_ctx:
                user_prompt += f"周围正文上下文（仅用于核对模糊符号下标，严禁画入正文文本）：\n{surrounding_ctx}\n"
            if feedback:
                user_prompt += f"上一次尝试未通过，请针对以下报错/差异修正：\n{feedback}\n"

            try:
                synth = flash_client.generate_json(
                    _L3_SYNTH_SYSTEM,
                    user_prompt,
                    images=[clean_crop_path, orig_crop_path],
                    max_image_side=1024,
                )
            except Exception as exc:  # noqa: BLE001 - fall back to L2 on any remote API error
                last_reason = f"Flash synthesis error: {exc}"
                break

            route = str(synth.get("route", "L2"))
            code = str(synth.get("code", "")).strip()
            if route in {"L2", "L2_photo", "L2_lineart"} or not code:
                fallback_is_photo = route == "L2_photo"
                last_reason = f"Flash routed figure to {route}"
                break

            fmt: Literal["cetz", "svg"] = "cetz" if route == "L3_cetz" else "svg"
            stem = f"{block.id}_l3_a{attempt}"
            ok, preview_png, compile_err = compile_l3_preview(
                code=code,
                fmt=fmt,
                out_dir=fig_dir,
                stem=stem,
                typst_bin=config.typst_bin,
            )
            if not ok or preview_png is None:
                feedback = f"Typst compile error: {compile_err}"
                last_reason = feedback
                continue

            # Local blank/degenerate structural gate before spending a Flash verify call
            edge_score = _compute_edge_overlap(clean_crop, preview_png)
            rendered_gray = cv2.cvtColor(imread_unicode(preview_png), cv2.COLOR_BGR2GRAY)
            if float(rendered_gray.std()) < 2.0 or edge_score < 0.01:
                feedback = f"Rendered preview is blank or structurally empty (edge_overlap={edge_score:.3f}); redraw all lines and labels."
                last_reason = feedback
                continue

            verify_prompt = (
                f"请复核图注为「{caption or block.id}」的 L3 渲染结果与原书去底图是否一致（边缘重合参考值 {edge_score:.2f}）。"
            )
            if surrounding_ctx:
                verify_prompt += f"\n周围正文上下文（供核对模糊符号下标）：\n{surrounding_ctx}"
            try:
                verify = flash_client.generate_json(
                    _L3_VERIFY_SYSTEM,
                    verify_prompt,
                    images=[clean_crop_path, preview_png],
                    max_image_side=1024,
                )
            except Exception as exc:  # noqa: BLE001 - fall back to L2 on any remote verify error
                last_reason = f"Flash visual-diff error: {exc}"
                break

            if bool(verify.get("pass")):
                if fmt == "svg":
                    final_svg = fig_dir / f"{stem}.svg"
                    success_asset = FigureAsset(
                        block_id=block.id,
                        route="L3_svg",
                        asset_path=str(final_svg),
                        code=code,
                        in_figure_labels=list(block.in_figure_spans),
                    )
                else:
                    success_asset = FigureAsset(
                        block_id=block.id,
                        route="L3_cetz",
                        asset_path=str(preview_png),
                        code=code,
                        in_figure_labels=list(block.in_figure_spans),
                    )
                break

            issues = verify.get("issues") or ["visual mismatch"]
            feedback = "Visual diff issues: " + "; ".join(str(x) for x in issues)
            last_reason = feedback

        if success_asset is not None:
            resolved[block.id] = success_asset
        else:
            resolved[block.id] = process_l2_figure(
                clean_crop=clean_crop,
                orig_crop=orig_crop,
                is_photo=fallback_is_photo,
                in_figure_spans=block.in_figure_spans,
                out_dir=fig_dir,
                block_id=block.id,
                fallback_reason=last_reason,
            )

    (workdir / "figures_resolved.json").write_text(
        json.dumps({k: v.model_dump() for k, v in resolved.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return resolved
