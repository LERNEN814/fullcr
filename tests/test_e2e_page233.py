from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
import pytest

from fullcr.config import FullCRConfig
from fullcr.pipeline import run_pipeline
from fullcr.schema import Block, FigureLabel, PageIR, PageMeta
from fullcr.stages.s1_restore import run_stage1
from fullcr.stages.s2_parse import ParserBackend

# Faithful vector SVG for Fig 17-9 (transmission line terminated by load impedance Z_2)
FIG_17_9_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="260" height="150" viewBox="0 0 260 150">
  <line x1="15" y1="40" x2="55" y2="40" stroke="#000" stroke-width="1.4" stroke-dasharray="5,4"/>
  <line x1="55" y1="40" x2="210" y2="40" stroke="#000" stroke-width="1.6"/>
  <line x1="15" y1="98" x2="55" y2="98" stroke="#000" stroke-width="1.4" stroke-dasharray="5,4"/>
  <line x1="55" y1="98" x2="210" y2="98" stroke="#000" stroke-width="1.6"/>
  <polygon points="105,36 116,40 105,44" fill="#000"/>
  <polygon points="184,36 195,40 184,44" fill="#000"/>
  <text x="108" y="28" font-family="Times New Roman, serif" font-style="italic" font-size="14" text-anchor="middle">İ(x)</text>
  <text x="108" y="55" font-family="Times New Roman, serif" font-size="13" text-anchor="middle">+</text>
  <text x="108" y="73" font-family="Times New Roman, serif" font-style="italic" font-size="14" text-anchor="middle">U̇(x)</text>
  <text x="108" y="92" font-family="Times New Roman, serif" font-size="13" text-anchor="middle">−</text>
  <text x="195" y="29" font-family="Times New Roman, serif" font-style="italic" font-size="14" text-anchor="middle">İ₂</text>
  <circle cx="210" cy="40" r="3.2" fill="#fff" stroke="#000" stroke-width="1.4"/>
  <circle cx="210" cy="98" r="3.2" fill="#fff" stroke="#000" stroke-width="1.4"/>
  <line x1="210" y1="43.2" x2="210" y2="53" stroke="#000" stroke-width="1.5"/>
  <rect x="202" y="53" width="16" height="32" fill="#fff" stroke="#000" stroke-width="1.5"/>
  <line x1="210" y1="85" x2="210" y2="94.8" stroke="#000" stroke-width="1.5"/>
  <text x="191" y="74" font-family="Times New Roman, serif" font-style="italic" font-size="13" text-anchor="middle">Z₂</text>
  <text x="231" y="50" font-family="Times New Roman, serif" font-size="13" text-anchor="middle">+</text>
  <text x="234" y="74" font-family="Times New Roman, serif" font-style="italic" font-size="14" text-anchor="middle">U̇₂</text>
  <text x="231" y="94" font-family="Times New Roman, serif" font-size="13" text-anchor="middle">−</text>
  <line x1="210" y1="126" x2="26" y2="126" stroke="#000" stroke-width="1.3"/>
  <polygon points="34,122 22,126 34,130" fill="#000"/>
  <text x="24" y="117" font-family="Times New Roman, serif" font-style="italic" font-size="14" text-anchor="middle">x</text>
  <text x="210" y="142" font-family="Times New Roman, serif" font-style="italic" font-size="13" text-anchor="middle">O</text>
</svg>"""


def _make_color_photo_page(path: Path) -> Path:
    img = np.full((1120, 800, 3), 245, dtype=np.uint8)
    # Continuous-tone colorful lab photo block in lower right
    h, w = 220, 300
    x = np.linspace(20, 235, w, dtype=np.uint8)[None, :]
    y = np.linspace(40, 220, h, dtype=np.uint8)[:, None]
    b = np.broadcast_to(x, (h, w)).copy()
    g = np.broadcast_to(y, (h, w)).copy()
    r = ((b.astype(np.int32) + g.astype(np.int32)) // 2).astype(np.uint8)
    img[620 : 620 + h, 440 : 440 + w] = np.stack([b, g, r], axis=-1)
    cv2.imwrite(str(path), img)
    return path


def test_milestone2_mixed_elements_end_to_end_offline_and_mock_flash(tmp_path: Path) -> None:
    """Milestone 2 acceptance: merged-cell table, 2-column layout, pseudocode, color L2 photo + search layer, reader note, multi-page merge."""
    folder = tmp_path / "m2_pages"
    folder.mkdir()
    _make_color_photo_page(folder / "01.png")
    _make_color_photo_page(folder / "02.png")

    class Milestone2Parser(ParserBackend):
        def parse_page(self, clean_page_path: Path, workdir: Path, page_idx: int = 0) -> PageIR:
            if page_idx == 0:
                return PageIR(
                    page_idx=0,
                    page_meta=PageMeta(width_px=800, height_px=1120, aspect_ratio=800 / 1120),
                    blocks=[
                        Block(id="p0_hdr", type="header", bbox_norm=(0.50, 0.02, 0.92, 0.05), reading_order=0, content="第 5 章 综合测试要素", align="right"),
                        Block(
                            id="p0_tbl",
                            type="table",
                            bbox_norm=(0.08, 0.08, 0.92, 0.28),
                            reading_order=1,
                            html_table=(
                                '<table>'
                                '<tr><th colspan="2">传输线参数</th><th>单位</th></tr>'
                                '<tr><td rowspan="2">阻抗</td><td>$Z_c$</td><td>$\\Omega$</td></tr>'
                                '<tr><td>$Z_2$</td><td>$\\Omega$</td></tr>'
                                '</table>'
                            ),
                        ),
                        Block(
                            id="p0_code",
                            type="pseudocode",
                            bbox_norm=(0.08, 0.32, 0.92, 0.50),
                            reading_order=2,
                            content="Algorithm ReflectionCoeff(Z2, Zc, gamma, x):\n  return ((Z2 - Zc) / (Z2 + Zc)) * exp(-2 * gamma * x)",
                        ),
                        Block(
                            id="p0_para",
                            type="paragraph",
                            bbox_norm=(0.08, 0.55, 0.52, 0.75),
                            reading_order=3,
                            content="图 5-1 为实验室实物照片，右侧面板标有关键接口名称。",
                        ),
                        Block(
                            id="p0_photo",
                            type="figure",
                            bbox_norm=(0.55, 0.55, 0.92, 0.75),
                            reading_order=4,
                            caption_block_id="p0_cap",
                            in_figure_spans=[FigureLabel(text="PORT-A", bbox_rel=(0.2, 0.3, 0.6, 0.48))],
                        ),
                        Block(
                            id="p0_cap",
                            type="figure_caption",
                            bbox_norm=(0.55, 0.76, 0.92, 0.80),
                            reading_order=5,
                            content="图 5-1 实验台实物照片",
                        ),
                        Block(id="p0_num", type="page_number", bbox_norm=(0.88, 0.94, 0.94, 0.97), reading_order=6, content="101", align="right"),
                    ],
                )
            # Page 2: balanced 2-column layout
            blocks = [
                Block(id="p1_hdr", type="header", bbox_norm=(0.50, 0.02, 0.92, 0.05), reading_order=0, content="第 5 章 双栏正文验证", align="right"),
            ]
            for i in range(4):
                blocks.append(
                    Block(
                        id=f"p1_l{i}",
                        type="paragraph",
                        bbox_norm=(0.08, 0.10 + i * 0.18, 0.47, 0.25 + i * 0.18),
                        reading_order=1 + i,
                        content=f"左栏第 {i + 1} 段正文，用于验证双栏自适应排版与跨页统一幅面。",
                    )
                )
            for i in range(4):
                blocks.append(
                    Block(
                        id=f"p1_r{i}",
                        type="paragraph",
                        bbox_norm=(0.53, 0.10 + i * 0.18, 0.92, 0.25 + i * 0.18),
                        reading_order=5 + i,
                        content=f"右栏第 {i + 1} 段正文，承接前页参数 $Z_c$ 与 $Z_2$ 定义。",
                    )
                )
            blocks.append(
                Block(id="p1_num", type="page_number", bbox_norm=(0.88, 0.94, 0.94, 0.97), reading_order=9, content="102", align="right")
            )
            return PageIR(
                page_idx=1,
                page_meta=PageMeta(width_px=800, height_px=1120, aspect_ratio=800 / 1120),
                blocks=blocks,
            )

    class Milestone2Flash:
        def generate_json(self, system_prompt: str, user_prompt: str, images: list[Path] | None = None, max_image_side: int = 1024) -> dict[str, Any]:
            if "p0_para" in user_prompt:
                return {
                    "ocr_patches": [],
                    "content_annotations": [
                        {
                            "target_block_id": "p0_para",
                            "category": "possible_erratum",
                            "note": "此处公式引用疑似勘误，请核对表 5-1。",
                        }
                    ],
                    "reader_notes": [
                        {
                            "nearest_block_id": "p0_para",
                            "side": "left",
                            "transcribed_note": "实验课重点：先校准端口 A",
                        }
                    ],
                }
            return {"ocr_patches": [], "content_annotations": [], "reader_notes": []}

    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False)
    out_pdf = tmp_path / "m2_merged.pdf"
    run_pipeline(
        folder,
        out_pdf,
        cfg,
        workdir=tmp_path / "m2_work",
        parser_backend=Milestone2Parser(),
        flash_client=Milestone2Flash(),
        use_neural_dewarp=False,
    )

    with pymupdf.open(out_pdf) as doc:
        assert doc.page_count == 2
        p0, p1 = doc[0], doc[1]
        t0, t1 = p0.get_text(), p1.get_text()
        assert "传输线参数" in t0
        assert "ReflectionCoeff" in t0
        assert len(p0.search_for("PORT-A")) >= 1
        assert "左栏第 1 段正文" in t1 and "右栏第 4 段正文" in t1
        annots0 = list(p0.annots())
        authors = {a.info.get("title", "") for a in annots0}
        assert authors == {"FullCR QA", "Reader Note"}
        # Unified page size across merged pages
        assert abs(p0.rect.width - p1.rect.width) <= 1.0
        assert abs(p0.rect.height - p1.rect.height) <= 1.0


def test_milestone1_page_233_real_stage1_and_golden_reconstruction(
    sample_page233_path: Path,
    tmp_path: Path,
) -> None:
    """Verify real Stage 1 restoration on samples/page_233.jpg + full Page 233 golden vector PDF assembly."""
    assert sample_page233_path.exists()
    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False)

    # First verify real Stage 1 crops left neighbor edge without clipping page 233
    s1 = run_stage1(sample_page233_path, tmp_path / "s1_only", cfg, use_neural_dewarp=False)
    assert s1.crop_box_px[0] > 40  # left neighbor/gutter cut
    assert s1.width_px >= 550 and s1.height_px >= 900

    class Page233GoldenParser(ParserBackend):
        def parse_page(self, clean_page_path: Path, workdir: Path, page_idx: int = 0) -> PageIR:
            return PageIR(
                page_idx=0,
                page_meta=PageMeta(width_px=s1.width_px, height_px=s1.height_px, aspect_ratio=s1.width_px / s1.height_px),
                blocks=[
                    Block(id="b_hdr", type="header", bbox_norm=(0.55, 0.02, 0.94, 0.05), reading_order=0, content="17.5  正弦稳态下均匀传输线上的行波", align="right"),
                    Block(id="b_p1", type="paragraph", bbox_norm=(0.08, 0.06, 0.94, 0.13), reading_order=1, content="coefficient）的概念。由于电压、电流的瞬时值表示式为入射波和反射波表示式的代数和，所以根据正弦量相量变换可知，与此对应，电压、电流的相量表示式则为入射波相量和反射波相量的同一代数和。于是，由式(17-21)可知有"),
                    Block(id="b_eq1a", type="display_math", bbox_norm=(0.12, 0.14, 0.94, 0.19), reading_order=2, latex=r"\dot{U} = \frac{1}{2}(\dot{U}_1 + Z_c \dot{I}_1)\mathrm{e}^{-\gamma x} + \frac{1}{2}(\dot{U}_1 - Z_c \dot{I}_1)\mathrm{e}^{\gamma x} = \dot{U}^+ + \dot{U}^-", equation_number="(17-41a)"),
                    Block(id="b_eq1b", type="display_math", bbox_norm=(0.12, 0.19, 0.94, 0.24), reading_order=3, latex=r"I = \frac{1}{2Z_c}(\dot{U}_1 + Z_c \dot{I}_1)\mathrm{e}^{-\gamma x} - \frac{1}{2Z_c}(\dot{U}_1 - Z_c \dot{I}_1)\mathrm{e}^{\gamma x} = \dot{I}^+ - \dot{I}^-", equation_number="(17-41b)"),
                    Block(id="b_p2", type="paragraph", bbox_norm=(0.08, 0.24, 0.45, 0.27), reading_order=4, content="而由式(17-27)可知有"),
                    Block(id="b_eq2a", type="display_math", bbox_norm=(0.12, 0.27, 0.94, 0.32), reading_order=5, latex=r"\dot{U} = \frac{1}{2}(\dot{U}_2 + Z_c \dot{I}_2)\mathrm{e}^{\gamma x} + \frac{1}{2}(\dot{U}_2 - Z_c \dot{I}_2)\mathrm{e}^{-\gamma x} = \dot{U}^+ + \dot{U}^-", equation_number="(17-42a)"),
                    Block(id="b_eq2b", type="display_math", bbox_norm=(0.12, 0.32, 0.94, 0.37), reading_order=6, latex=r"\dot{I} = \frac{1}{2Z_c}(\dot{U}_2 + Z_c \dot{I}_2)\mathrm{e}^{\gamma x} - \frac{1}{2Z_c}(\dot{U}_2 - Z_c \dot{I}_2)\mathrm{e}^{-\gamma x} = \dot{I}^+ - \dot{I}^-", equation_number="(17-42b)"),
                    Block(id="b_p3", type="paragraph", bbox_norm=(0.08, 0.37, 0.94, 0.45), reading_order=7, content=r"式中，入射波和反射波的确定与 $x$ 轴的取法有关。对于式(17-42)，其 $x$ 轴的原点取在负载所在的终端点，$x$ 轴自右向左。因此，由于 $\dot{U}^+ = \frac{1}{2}(\dot{U}_2 + Z_c \dot{I}_2)\mathrm{e}^{\gamma x}$ 是向负 $x$ 轴方向（由始端指向终端）传播的波，所以它是入射波，而 $\dot{U}^- = \frac{1}{2}(\dot{U}_2 - Z_c \dot{I}_2)\mathrm{e}^{-\gamma x}$ 自然就是反射波。"),
                    Block(id="b_p4", type="paragraph", bbox_norm=(0.08, 0.46, 0.94, 0.50), reading_order=8, content=r"传输线上任一点的反射系数 $N$ 定义为该点的反射波与入射波的电压相量或电流相量之比，即"),
                    Block(id="b_eq3", type="display_math", bbox_norm=(0.18, 0.50, 0.94, 0.55), reading_order=9, latex=r"N = \frac{\dot{U}^-}{\dot{U}^+} = \frac{\dot{I}^-}{\dot{I}^+}", equation_number="(17-43)"),
                    Block(id="b_p5", type="paragraph", bbox_norm=(0.08, 0.56, 0.62, 0.67), reading_order=10, content=r"由于通常以反射系数来表征负载终端不匹配的程度以及反射波的大小，即与负载阻抗关系密切，所以，采用以终端电压相量 $\dot{U}_2$ 和电流相量 $\dot{I}_2$ 表示入射波和反射波的相量式(17-42)来表示反射系数。设传输线终端所接的负载阻抗为 $Z_2$，如图 17-9 所示，则有"),
                    Block(id="b_eq4", type="display_math", bbox_norm=(0.12, 0.67, 0.62, 0.71), reading_order=11, latex=r"\dot{U}_2 = \dot{I}_2 Z_2", equation_number="(17-44)"),
                    Block(id="b_fig9", type="figure", bbox_norm=(0.65, 0.56, 0.94, 0.67), reading_order=12, caption_block_id="b_cap9"),
                    Block(id="b_cap9", type="figure_caption", bbox_norm=(0.65, 0.67, 0.94, 0.71), reading_order=13, content=r"图 17-9  终端接负载阻抗 $Z_2$ 的传输线"),
                    Block(id="b_p6", type="paragraph", bbox_norm=(0.08, 0.72, 0.94, 0.76), reading_order=14, content=r"将式(17-44)代入式(17-42)再利用定义式(17-43)可得线上距终端 $x$ 远处一点的反射系数"),
                    Block(id="b_eq5", type="display_math", bbox_norm=(0.18, 0.76, 0.94, 0.81), reading_order=15, latex=r"N = \frac{\dot{U}^-}{\dot{U}^+} = \frac{\dot{I}^-}{\dot{I}^+} = \frac{Z_2 - Z_c}{Z_2 + Z_c}\mathrm{e}^{-2\gamma x}", equation_number="(17-45)"),
                    Block(id="b_p7", type="paragraph", bbox_norm=(0.08, 0.82, 0.94, 0.88), reading_order=16, content=r"若将式(17-41)代入式(17-43)再利用式(17-42)求出终端电压、电流与始端电压、电流之间的关系代入之并考虑到式(17-44)同样可以得到如式(17-45)所示的距终端 $x$ 远处的反射系数。"),
                    Block(id="b_p8", type="paragraph", bbox_norm=(0.08, 0.88, 0.94, 0.94), reading_order=17, content=r"由式(17-45)可知，在正弦稳态下，反射系数通常为一复数，它不仅反映了反射波与入射波的大小之比，而且也反映了两者之间的相位关系，它既随 $x$ 而变又与负载阻抗 $Z_2$ 有关。因此，反射系数还反映了负载对传输线传输特性的影响以及反射波产生的原因。"),
                    Block(id="b_p9", type="paragraph", bbox_norm=(0.08, 0.94, 0.94, 0.97), reading_order=18, content=r"显然，在反射系数的一般定义式(17-45)中令 $x = 0$ 即可得到终端处即负载阻抗 $Z_2$ 所在点的反射系数 $N_2$ 为"),
                    Block(id="b_pnum", type="page_number", bbox_norm=(0.88, 0.97, 0.95, 0.995), reading_order=19, content="233", align="right"),
                ],
            )

    class Page233MockFlash:
        def generate_json(self, system_prompt: str, user_prompt: str, images: list[Path] | None = None, max_image_side: int = 1024) -> dict[str, Any]:
            if "verify" in system_prompt.lower() or "复核" in system_prompt:
                return {"pass": True, "issues": []}
            if "L3_svg" in system_prompt:
                return {"route": "L3_svg", "code": FIG_17_9_SVG}
            return {
                "ocr_patches": [
                    {
                        "block_id": "b_eq1b",
                        "field": "latex",
                        "old_value": r"I = \frac{1}{2Z_c}(\dot{U}_1 + Z_c \dot{I}_1)\mathrm{e}^{-\gamma x} - \frac{1}{2Z_c}(\dot{U}_1 - Z_c \dot{I}_1)\mathrm{e}^{\gamma x} = \dot{I}^+ - \dot{I}^-",
                        "new_value": r"\dot{I} = \frac{1}{2Z_c}(\dot{U}_1 + Z_c \dot{I}_1)\mathrm{e}^{-\gamma x} - \frac{1}{2Z_c}(\dot{U}_1 - Z_c \dot{I}_1)\mathrm{e}^{\gamma x} = \dot{I}^+ - \dot{I}^-",
                        "visual_evidence": "原书左端清晰印有相量点号 \\dot{I}",
                    }
                ],
                "content_annotations": [
                    {
                        "target_block_id": "b_eq1b",
                        "category": "ink_obscured",
                        "note": "此处符号被黑笔涂改；按式(17-43) N=İ⁻/İ⁺ 与式(17-45)推导应为减号。",
                    },
                    {
                        "target_block_id": "b_eq2b",
                        "category": "ink_obscured",
                        "note": "此处符号被黑笔涂改；与式(17-41b)一致，应为 İ⁺−İ⁻。",
                    },
                ],
                "reader_notes": [],
            }

    out_pdf = tmp_path / "page_233_reconstructed.pdf"
    workdir = tmp_path / "p233_work"
    run_pipeline(
        sample_page233_path,
        out_pdf,
        cfg,
        workdir=workdir,
        parser_backend=Page233GoldenParser(),
        flash_client=Page233MockFlash(),
        use_neural_dewarp=False,
    )

    assert out_pdf.exists()
    assert (workdir / "page_001" / "diff_preview.png").exists()
    with pymupdf.open(out_pdf) as doc:
        assert doc.page_count == 1
        page = doc[0]
        text = page.get_text()
        for expected in ("17.5", "正弦稳态下均匀传输线上的行波", "反射系数", "(17-41a)", "(17-44)", "(17-45)", "图 17-9", "233"):
            assert expected in text, f"Missing expected text: {expected}"
        assert "一个角" not in text
        annots = list(page.annots())
        assert len(annots) == 2
        assert all(a.info.get("title") == "FullCR QA" for a in annots)


@pytest.mark.e2e
def test_milestone1_page_233_real_gpu_acceptance(sample_page233_path: Path, tmp_path: Path) -> None:
    """Live RTX 5060 GPU acceptance on samples/page_233.jpg (requires mineru installed)."""
    import importlib.util

    import torch

    if importlib.util.find_spec("mineru") is None:
        pytest.skip("mineru package not installed in environment; install optional extra `[parse]` to run live E2E")

    cfg = FullCRConfig.from_env()
    if not cfg.flash_api_key:
        cfg.offline = True

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    out_pdf = tmp_path / "live_page_233.pdf"
    workdir = tmp_path / "live_work"
    run_pipeline(sample_page233_path, out_pdf, cfg, workdir=workdir, use_neural_dewarp=True)

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        assert peak_gb <= cfg.vram_budget_gb

    assert out_pdf.exists()
    assert (workdir / "page_001" / "diff_preview.png").exists()
    with pymupdf.open(out_pdf) as doc:
        assert doc.page_count == 1
        text = doc[0].get_text()
        for expected in ("17.5", "反射系数", "(17-41a)", "(17-44)", "(17-45)", "233"):
            assert expected in text
        assert "一个角" not in text
