from __future__ import annotations

import re
import shutil
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import pymupdf

from fullcr.config import FullCRConfig
from fullcr.flash_client import FlashClient, FlashClientProtocol, FlashConfigError
from fullcr.schema import PageIR, RollingContext
from fullcr.stages.s1_restore import RestoreOutputs, imread_unicode, run_stage1
from fullcr.stages.s2_parse import ParserBackend, run_stage2
from fullcr.stages.s3_diagrams import run_stage3
from fullcr.stages.s4_qa import run_stage4
from fullcr.stages.s5_typst import compute_page_size_mm, run_stage5
from fullcr.stages.s6_pdf_post import merge_pdfs, run_stage6


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _natural_sort_key(path: Path) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", path.name.lower())]


def parse_page_range(spec: str | None, total_pages: int) -> list[int]:
    """Parse 1-indexed page ranges like '1-3, 5, 71' into 0-indexed page indices."""
    if total_pages <= 0:
        return []
    if not spec or not spec.strip():
        return list(range(total_pages))
    seen: set[int] = set()
    indices: list[int] = []
    for raw_part in re.split(r"[,，;]+", spec.strip()):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            try:
                lo = int(bounds[0].strip()) if bounds[0].strip() else 1
                hi = int(bounds[1].strip()) if bounds[1].strip() else total_pages
            except ValueError as exc:
                raise ValueError(f"Invalid page range token: {part!r}") from exc
            if lo < 1 or hi < lo:
                raise ValueError(f"Invalid page range bounds: {part!r}")
            for p in range(lo, min(hi, total_pages) + 1):
                idx = p - 1
                if idx not in seen:
                    seen.add(idx)
                    indices.append(idx)
        else:
            try:
                p = int(part)
            except ValueError as exc:
                raise ValueError(f"Invalid page number: {part!r}") from exc
            if p < 1:
                raise ValueError(f"Page numbers must be >= 1, got {p}")
            if p <= total_pages:
                idx = p - 1
                if idx not in seen:
                    seen.add(idx)
                    indices.append(idx)
    if not indices:
        raise ValueError(f"Page range {spec!r} matched 0 pages (document has {total_pages} pages).")
    return indices


def collect_input_pages(
    input_path: Path,
    workdir: Path,
    pdf_dpi: int = 300,
    pages: str | None = None,
) -> list[Path]:
    """Expand a single image, image directory, or scanned PDF into an ordered list of page image paths."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    if input_path.is_dir():
        imgs = sorted(
            (p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS),
            key=_natural_sort_key,
        )
        if not imgs:
            raise ValueError(f"No supported images found in directory: {input_path}")
        selected = parse_page_range(pages, len(imgs))
        return [imgs[i] for i in selected]

    suffix = input_path.suffix.lower()
    if suffix in _IMAGE_EXTS:
        return [input_path]

    if suffix == ".pdf":
        out_pages: list[Path] = []
        zoom = pdf_dpi / 72.0
        with pymupdf.open(input_path) as doc:
            if doc.page_count == 0:
                raise ValueError(f"Input PDF has 0 pages: {input_path}")
            selected = parse_page_range(pages, doc.page_count)
            for out_idx, src_idx in enumerate(selected):
                pdir = workdir / f"page_{out_idx + 1:03d}"
                pdir.mkdir(parents=True, exist_ok=True)
                out_png = pdir / "input.png"
                page = doc[src_idx]
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
                pix.save(str(out_png))
                out_pages.append(out_png)
        return out_pages

    raise ValueError(f"Unsupported input format: {input_path.suffix}")


def _load_cached_stage1(pdir: Path) -> RestoreOutputs | None:
    dew = pdir / "dewarped_orig.png"
    cln = pdir / "clean_page.png"
    msk = pdir / "handwriting_mask.png"
    if dew.exists() and cln.exists() and msk.exists():
        im = imread_unicode(dew)
        h, w = im.shape[:2]
        return RestoreOutputs(
            dewarped_orig_path=dew,
            clean_page_path=cln,
            handwriting_mask_path=msk,
            width_px=w,
            height_px=h,
            crop_box_px=(0, 0, w, h),
        )
    return None


def _compute_unified_page_size_mm(page_irs: list[PageIR]) -> tuple[float, float]:
    ratios = [ir.page_meta.aspect_ratio for ir in page_irs if ir.page_meta.aspect_ratio > 0]
    med_ratio = statistics.median(ratios) if ratios else (185.0 / 260.0)
    return compute_page_size_mm(med_ratio)


def run_pipeline(
    input_path: Path,
    output_pdf: Path,
    config: FullCRConfig,
    workdir: Path | None = None,
    resume: bool = False,
    keep_workdir: bool = True,
    pages: str | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    parser_backend: ParserBackend | None = None,
    flash_client: FlashClientProtocol | None = None,
    use_neural_dewarp: bool = True,
) -> Path:
    """Execute the full 6-stage FullCR DAG from book photos/PDF to annotated high-fidelity vector PDF."""

    def _emit(stage: str, page: int, total: int, message: str) -> None:
        if progress_cb is not None:
            progress_cb({"stage": stage, "page": page, "total_pages": total, "message": message})

    auto_temp_dir: Path | None = None
    if workdir is None:
        if keep_workdir:
            active_workdir = (output_pdf.resolve().parent / f".{output_pdf.stem}_fullcr_work").resolve()
            active_workdir.mkdir(parents=True, exist_ok=True)
        else:
            auto_temp_dir = Path(tempfile.mkdtemp(prefix="fullcr_")).resolve()
            active_workdir = auto_temp_dir
    else:
        active_workdir = workdir.resolve()
        active_workdir.mkdir(parents=True, exist_ok=True)

    active_flash: FlashClientProtocol | None = None
    if not config.offline:
        if flash_client is not None:
            active_flash = flash_client
        elif config.flash_api_key:
            active_flash = FlashClient(config)
        else:
            raise FlashConfigError(
                "Online mode requires FULLCR_FLASH_API_KEY (or GEMINI_API_KEY), or pass --offline."
            )

    try:
        input_pages = collect_input_pages(input_path, active_workdir, pdf_dpi=config.pdf_dpi, pages=pages)
        total = len(input_pages)
        _emit("init", 0, total, f"准备处理 {total} 页文档")

        # Phase A: Sequential Local GPU Stages (Stage 1 -> Stage 2) to stay <= 6.5 GB VRAM
        restore_outputs: list[RestoreOutputs] = []
        page_irs: list[PageIR] = []

        for idx, page_img in enumerate(input_pages):
            pdir = active_workdir / f"page_{idx + 1:03d}"
            pdir.mkdir(parents=True, exist_ok=True)

            _emit("stage1", idx + 1, total, f"第 {idx + 1}/{total} 页：图像展平与去底增强")
            s1_out = _load_cached_stage1(pdir) if resume else None
            if s1_out is None:
                s1_out = run_stage1(
                    page_img,
                    pdir,
                    config,
                    use_neural_dewarp=use_neural_dewarp,
                )
            restore_outputs.append(s1_out)

            _emit("stage2", idx + 1, total, f"第 {idx + 1}/{total} 页：MinerU 版面与公式解析")
            ir_cache = pdir / "page_ir.json"
            if resume and ir_cache.exists():
                page_ir = PageIR.model_validate_json(ir_cache.read_text(encoding="utf-8"))
            else:
                page_ir = run_stage2(
                    s1_out.clean_page_path,
                    pdir,
                    config,
                    backend=parser_backend,
                    page_idx=idx,
                )
            page_irs.append(page_ir)

        # Keep per-page orientation fidelity when mixing portrait + landscape sheets
        has_mixed_orient = (
            any(ir.page_meta.aspect_ratio > 1.05 for ir in page_irs)
            and any(ir.page_meta.aspect_ratio <= 1.05 for ir in page_irs)
        )
        unified_page_size_mm = None if has_mixed_orient else _compute_unified_page_size_mm(page_irs)

        # Phase B: Per-page concurrent (Stage 3 || Stage 4) -> Stage 5 -> Stage 6 with rolling QA context
        rolling_ctx = RollingContext()
        final_page_pdfs: list[Path] = []

        for idx, (s1_out, page_ir) in enumerate(zip(restore_outputs, page_irs)):
            pdir = active_workdir / f"page_{idx + 1:03d}"

            _emit("stage3_4", idx + 1, total, f"第 {idx + 1}/{total} 页：插图矢量化与内容校验")
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_s3 = pool.submit(
                    run_stage3,
                    page_ir,
                    s1_out.clean_page_path,
                    s1_out.dewarped_orig_path,
                    pdir,
                    config,
                    active_flash,
                )
                fut_s4 = pool.submit(
                    run_stage4,
                    page_ir,
                    s1_out.dewarped_orig_path,
                    pdir,
                    config,
                    active_flash,
                    rolling_ctx,
                )
                figures = fut_s3.result()
                patched_ir, qa_result, rolling_ctx = fut_s4.result()

            _emit("stage5", idx + 1, total, f"第 {idx + 1}/{total} 页：Typst 矢量排版编译")
            page_sz = unified_page_size_mm or compute_page_size_mm(patched_ir.page_meta.aspect_ratio)
            _, raw_pdf, anchors = run_stage5(
                patched_ir,
                figures,
                pdir,
                config,
                page_size_mm=page_sz,
            )
            _emit("stage6", idx + 1, total, f"第 {idx + 1}/{total} 页：批注注入与视觉对照生成")
            final_pdf, _ = run_stage6(
                raw_pdf,
                s1_out.dewarped_orig_path,
                qa_result,
                anchors,
                figures,
                pdir,
            )
            final_page_pdfs.append(final_pdf)

        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        if len(final_page_pdfs) == 1:
            shutil.copy2(final_page_pdfs[0], output_pdf)
        else:
            merge_pdfs(final_page_pdfs, output_pdf)

        _emit("done", total, total, f"完成：{output_pdf.name}")
        return output_pdf
    finally:
        if auto_temp_dir is not None and not keep_workdir:
            shutil.rmtree(auto_temp_dir, ignore_errors=True)
