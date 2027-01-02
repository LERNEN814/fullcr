from pathlib import Path

import pymupdf

from fullcr.config import FullCRConfig
from fullcr.schema import Block, FigureAsset, PageIR, PageMeta
from fullcr.stages.s5_typst import (
    html_table_to_typst,
    latex_to_typst_math,
    render_page_typst,
    run_stage5,
    select_cjk_fonts,
    solve_layout_bands,
)


def test_latex_to_typst_math_preserves_phasor_dots_and_upright_e() -> None:
    latex = r"\dot{U} = \frac{1}{2}(\dot{U}_1 + Z_c \dot{I}_1)\mathrm{e}^{-\gamma x} + \dot{U}^-"
    typ = latex_to_typst_math(latex)
    assert "dot(U)" in typ
    assert "dot(I)" in typ
    assert "upright(e)" in typ


def test_html_table_to_typst_handles_colspan_and_rowspan(tmp_path: Path) -> None:
    html = (
        '<table>'
        '<tr><th colspan="2">传输线参数</th><th>单位</th></tr>'
        '<tr><td rowspan="2">阻抗</td><td>$Z_c$</td><td>$\\Omega$</td></tr>'
        '<tr><td>$Z_2$</td><td>$\\Omega$</td></tr>'
        '</table>'
    )
    typ_tbl = html_table_to_typst(html)
    assert "table.cell(colspan: 2)" in typ_tbl
    assert "table.cell(rowspan: 2)" in typ_tbl

    # Verify the generated table compiles cleanly with Typst
    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=1000, height_px=1400, aspect_ratio=1000 / 1400),
        blocks=[
            Block(
                id="b_tbl",
                type="table",
                bbox_norm=(0.1, 0.2, 0.9, 0.5),
                reading_order=0,
                html_table=html,
            )
        ],
    )
    cfg = FullCRConfig.from_env(offline=True)
    _typ_path, pdf_path, _anchors = run_stage5(ir, {}, tmp_path / "tbl_work", cfg)
    assert pdf_path.exists()
    with pymupdf.open(pdf_path) as doc:
        assert doc.page_count == 1
        assert "传输线参数" in doc[0].get_text()


def test_horizontal_band_solver_detects_side_by_side_figure_and_multi_column() -> None:
    # Page 233-like layout: top flow -> middle left prose+eq beside right figure+caption -> bottom flow
    blocks = [
        Block(id="b1", type="paragraph", bbox_norm=(0.10, 0.10, 0.90, 0.22), reading_order=0, content="顶部段落"),
        Block(id="b2", type="paragraph", bbox_norm=(0.10, 0.35, 0.58, 0.50), reading_order=1, content="左侧段落"),
        Block(id="b3", type="display_math", bbox_norm=(0.12, 0.52, 0.56, 0.58), reading_order=2, latex=r"\dot{U}_2 = \dot{I}_2 Z_2", equation_number="(17-44)"),
        Block(id="b4", type="figure", bbox_norm=(0.62, 0.36, 0.92, 0.54), reading_order=3, caption_block_id="b5"),
        Block(id="b5", type="figure_caption", bbox_norm=(0.62, 0.55, 0.92, 0.60), reading_order=4, content="图 17-9 传输线"),
        Block(id="b6", type="paragraph", bbox_norm=(0.10, 0.65, 0.90, 0.80), reading_order=5, content="底部段落"),
    ]
    bands = solve_layout_bands(blocks)
    kinds = [band["kind"] for band in bands]
    assert kinds == ["flow", "side_by_side", "flow"]
    mid = bands[1]
    assert len(mid["left"]) == 2
    assert len(mid["right"]) == 2
    assert 0.50 <= mid["left_ratio"] <= 0.72

    # Balanced 2-column academic page
    twocol = [
        Block(id=f"l{i}", type="paragraph", bbox_norm=(0.08, 0.10 + i * 0.18, 0.47, 0.25 + i * 0.18), reading_order=i, content=f"左栏{i}")
        for i in range(4)
    ] + [
        Block(id=f"r{i}", type="paragraph", bbox_norm=(0.53, 0.10 + i * 0.18, 0.92, 0.25 + i * 0.18), reading_order=4 + i, content=f"右栏{i}")
        for i in range(4)
    ]
    mc_bands = solve_layout_bands(twocol)
    assert any(b["kind"] == "multi_column" for b in mc_bands)


def test_side_by_side_band_not_swallowed_by_closely_following_full_width_paragraph() -> None:
    """Regression: a full-width paragraph 0.01 below a side-by-side figure+eq band must stay in its own flow band."""
    blocks = [
        Block(id="p5", type="paragraph", bbox_norm=(0.08, 0.56, 0.62, 0.67), reading_order=0, content="左段"),
        Block(id="eq4", type="display_math", bbox_norm=(0.12, 0.67, 0.62, 0.71), reading_order=1, latex=r"\dot{U}_2 = \dot{I}_2 Z_2", equation_number="(17-44)"),
        Block(id="fig9", type="figure", bbox_norm=(0.65, 0.56, 0.94, 0.67), reading_order=2, caption_block_id="cap9"),
        Block(id="cap9", type="figure_caption", bbox_norm=(0.65, 0.67, 0.94, 0.71), reading_order=3, content="图 17-9"),
        Block(id="p6", type="paragraph", bbox_norm=(0.08, 0.72, 0.94, 0.76), reading_order=4, content="紧邻下方的全宽段落"),
    ]
    bands = solve_layout_bands(blocks)
    assert [b["kind"] for b in bands] == ["side_by_side", "flow"]
    assert {b.id for b in bands[0]["left"]} == {"p5", "eq4"}
    assert {b.id for b in bands[0]["right"]} == {"fig9", "cap9"}
    assert [b.id for b in bands[1]["blocks"]] == ["p6"]


def test_box_fit_shrinks_overflowing_page_to_single_page(tmp_path: Path) -> None:
    # Construct dense text that overflows to 2 pages at 10.5pt (no Box-Fit) but fits 1 page after <= 8% shrink
    para_text = "由式(17-45)可知，在正弦稳态下，反射系数通常为一复数，它不仅反映了反射波与入射波的大小之比，而且也反映了两者之间的相位关系。" * 2
    blocks = [
        Block(
            id=f"p_{i:02d}",
            type="paragraph",
            bbox_norm=(0.10, 0.02 + i * 0.058, 0.90, 0.07 + i * 0.058),
            reading_order=i,
            content=para_text,
        )
        for i in range(16)
    ]
    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=1000, height_px=1400, aspect_ratio=1000 / 1400),
        blocks=blocks,
    )
    # First prove it overflows without Box-Fit retries
    cfg_no_fit = FullCRConfig.from_env(offline=True, max_boxfit_retries=0)
    _, pdf_raw, _ = run_stage5(ir, {}, tmp_path / "no_fit", cfg_no_fit)
    with pymupdf.open(pdf_raw) as doc:
        assert doc.page_count == 2

    # With Box-Fit (2 retries, <= 8% shrink), it must fit on 1 page
    cfg = FullCRConfig.from_env(offline=True, max_boxfit_retries=2)
    _typ_path, pdf_path, anchors = run_stage5(ir, {}, tmp_path / "boxfit", cfg)
    with pymupdf.open(pdf_path) as doc:
        assert doc.page_count == 1
    assert len(anchors) >= 13


def test_typst_query_extracts_exact_block_anchor_coordinates(tmp_path: Path) -> None:
    svg_file = tmp_path / "fig.svg"
    svg_file.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="120" viewBox="0 0 200 120">'
        '<line x1="10" y1="30" x2="180" y2="30" stroke="#000" stroke-width="2"/>'
        "</svg>",
        encoding="utf-8",
    )
    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=1000, height_px=1400, aspect_ratio=1000 / 1400),
        blocks=[
            Block(id="b_hdr", type="header", bbox_norm=(0.50, 0.02, 0.92, 0.05), reading_order=0, content="17.5 正弦稳态下均匀传输线上的行波", align="right"),
            Block(id="b_p1", type="paragraph", bbox_norm=(0.10, 0.10, 0.90, 0.18), reading_order=1, content="传输线上任一点的反射系数 $N$ 定义为反射波与入射波之比。"),
            Block(id="b_eq1", type="display_math", bbox_norm=(0.15, 0.22, 0.90, 0.30), reading_order=2, latex=r"\dot{U} = \dot{U}^+ + \dot{U}^-", equation_number="(17-41a)"),
            Block(id="b_fig", type="figure", bbox_norm=(0.60, 0.35, 0.92, 0.50), reading_order=3, caption_block_id="b_cap"),
            Block(id="b_cap", type="figure_caption", bbox_norm=(0.60, 0.51, 0.92, 0.55), reading_order=4, content="图 17-9 传输线"),
            Block(id="b_pnum", type="page_number", bbox_norm=(0.86, 0.94, 0.93, 0.97), reading_order=5, content="233", align="right"),
        ],
    )
    figures = {
        "b_fig": FigureAsset(block_id="b_fig", route="L3_svg", asset_path=str(svg_file)),
    }
    cfg = FullCRConfig.from_env(offline=True)
    _typ_path, pdf_path, anchors = run_stage5(ir, figures, tmp_path / "anchors", cfg)

    anchor_map = {a.block_id: a for a in anchors}
    assert "b_p1" in anchor_map
    assert "b_eq1" in anchor_map
    assert "b_fig" in anchor_map
    assert anchor_map["b_eq1"].page == 1
    assert anchor_map["b_eq1"].x_pt > 0 and anchor_map["b_eq1"].y_pt > 0
    assert anchor_map["b_fig"].width_pt is not None and anchor_map["b_fig"].width_pt > 0

    with pymupdf.open(pdf_path) as doc:
        text = doc[0].get_text()
        assert "正弦稳态下均匀传输线上的行波" in text
        assert "(17-41a)" in text
        assert "233" in text


def test_cjk_font_selection_always_returns_available_fonts() -> None:
    fonts = select_cjk_fonts()
    assert set(fonts.keys()) >= {"serif", "sans", "caption", "mono"}
    assert all(isinstance(v, str) and len(v) > 0 for v in fonts.values())


def test_run_stage5_accepts_relative_workdir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=1000, height_px=1400, aspect_ratio=1000 / 1400),
        blocks=[
            Block(id="b1", type="paragraph", bbox_norm=(0.1, 0.1, 0.9, 0.2), reading_order=0, content="相对路径测试"),
        ],
    )
    cfg = FullCRConfig.from_env(offline=True)
    _typ_path, pdf_path, anchors = run_stage5(ir, {}, Path("rel_work/sub"), cfg)
    assert pdf_path.exists()
    assert len(anchors) == 1


def test_typst_fonts_query_returns_nonempty_installed_fonts_without_gbk_error() -> None:
    """Critical #1: UTF-8 decoding must return actual Windows installed fonts (> 10), not empty set."""
    from fullcr.stages.s5_typst import _query_available_typst_fonts

    _query_available_typst_fonts.cache_clear()
    fonts = _query_available_typst_fonts()
    assert len(fonts) > 10


def test_malformed_latex_and_justify_header_compile_safely_with_proper_indent_and_grid_margins(tmp_path: Path) -> None:
    """Critical #4 + Important #2: broken LaTeX never crashes Typst, par indent applies after eqs, grid fits margin, wide eq never overlaps tag."""
    svg_file = tmp_path / "f.svg"
    svg_file.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100"><rect width="200" height="100" fill="none" stroke="#000"/></svg>',
        encoding="utf-8",
    )
    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=1000, height_px=1400, aspect_ratio=1000 / 1400),
        blocks=[
            Block(id="b_hdr", type="header", bbox_norm=(0.5, 0.02, 0.9, 0.05), reading_order=0, content="页眉测试", align="justify"),
            Block(id="b_eq_bad", type="display_math", bbox_norm=(0.1, 0.10, 0.9, 0.16), reading_order=1, latex=r"\frac{1}{2", equation_number="(17-1)"),
            Block(id="b_p_after", type="paragraph", bbox_norm=(0.1, 0.18, 0.9, 0.25), reading_order=2, content="公式后的第一段正文，应当具有首行两字缩进。"),
            Block(id="b_eq_wide", type="display_math", bbox_norm=(0.1, 0.28, 0.9, 0.35), reading_order=3, latex=r"\dot{U} = \frac{1}{2}(\dot{U}_1 + Z_c \dot{I}_1)\mathrm{e}^{-\gamma x} + \frac{1}{2}(\dot{U}_1 - Z_c \dot{I}_1)\mathrm{e}^{\gamma x} + \frac{1}{2}(\dot{U}_2 + Z_c \dot{I}_2)", equation_number="(17-99)"),
            Block(id="b_left", type="paragraph", bbox_norm=(0.08, 0.45, 0.60, 0.60), reading_order=4, content="左侧文字"),
            Block(id="b_right", type="figure", bbox_norm=(0.64, 0.45, 0.92, 0.60), reading_order=5),
        ],
    )
    figures = {"b_right": FigureAsset(block_id="b_right", route="L3_svg", asset_path=str(svg_file))}
    cfg = FullCRConfig.from_env(offline=True)
    typ_path, pdf_path, _anchors = run_stage5(ir, figures, tmp_path / "hard_s5", cfg)

    typ_src = typ_path.read_text(encoding="utf-8")
    assert "all: true" in typ_src
    assert "fr," in typ_src  # side_by_side uses fr instead of % + gutter overflow
    assert pdf_path.exists()
    with pymupdf.open(pdf_path) as doc:
        page = doc[0]
        assert "(17-99)" in page.get_text()
        # Check paragraph after display_math is indented (x0 > left margin 15mm=42.52pt + 12pt)
        hits = page.search_for("公式后的第一段正文")
        assert hits and hits[0].x0 > 55.0


def test_paragraph_starting_with_parenthesis_or_bracket_compiles_without_anchor_call_error(tmp_path: Path) -> None:
    """Regression: text starting with '(' or '[' right after #context [...] must not be parsed by Typst as a function call."""
    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=800, height_px=1120, aspect_ratio=800 / 1120),
        blocks=[
            Block(id="b_p1", type="paragraph", bbox_norm=(0.08, 0.05, 0.92, 0.14), reading_order=0, content="(efficient)的概念。"),
            Block(id="b_t1", type="title", bbox_norm=(0.08, 0.16, 0.92, 0.22), reading_order=1, content="(1) 行波基本概念"),
            Block(id="b_p2", type="paragraph", bbox_norm=(0.08, 0.24, 0.92, 0.32), reading_order=2, content="[注] 括号开头段落。"),
        ],
    )
    cfg = FullCRConfig.from_env(offline=True)
    _, pdf_path, anchors = run_stage5(ir, {}, tmp_path / "paren_s5", cfg)
    assert pdf_path.exists()
    assert len(anchors) == 3
    with pymupdf.open(pdf_path) as doc:
        txt = doc[0].get_text()
        assert "(efficient)" in txt
        assert "(1) 行波基本概念" in txt
        assert "[注]" in txt


def test_figure_caption_stays_paired_with_parent_figure_in_side_by_side_band() -> None:
    """Regression (analog_p3 Fig 7): a figure_caption sitting slightly below left prose y1 must stay attached to its figure."""
    blocks = [
        Block(id="q2", type="paragraph", bbox_norm=(0.08, 0.60, 0.55, 0.81), reading_order=0, content="2. 电路如图 7 所示：(1)(2)(3)..."),
        Block(id="fig7", type="figure", bbox_norm=(0.60, 0.62, 0.92, 0.80), reading_order=1, caption_block_id="cap7"),
        Block(id="cap7", type="figure_caption", bbox_norm=(0.68, 0.825, 0.84, 0.855), reading_order=2, content="图 7"),
    ]
    bands = solve_layout_bands(blocks)
    assert len(bands) == 1
    assert bands[0]["kind"] == "side_by_side"
    assert [b.id for b in bands[0]["left"]] == ["q2"]
    assert [b.id for b in bands[0]["right"]] == ["fig7", "cap7"]


def test_landscape_page_sizing_proportional_figure_width_centered_title_and_wide_equation_fit(tmp_path: Path) -> None:
    """Landscape pages use landscape mm dimensions; centered titles align center; small figures keep proportional width; wide math stays inside column."""
    svg_file = tmp_path / "diag.svg"
    svg_file.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="180" viewBox="0 0 300 180">'
        '<rect x="10" y="10" width="280" height="160" fill="none" stroke="#000" stroke-width="2"/>'
        "</svg>",
        encoding="utf-8",
    )
    # 1) Portrait page with centered title and narrow 42%-wide flow figure (must NOT bloat to 100%)
    ir_portrait = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=1000, height_px=1414, aspect_ratio=1000 / 1414),
        blocks=[
            Block(id="t_c", type="title", bbox_norm=(0.25, 0.05, 0.75, 0.09), reading_order=0, content="期末考试 A 卷", align="center"),
            Block(id="f_mid", type="figure", bbox_norm=(0.29, 0.25, 0.71, 0.45), reading_order=1, caption_block_id="c_mid"),
            Block(id="c_mid", type="figure_caption", bbox_norm=(0.40, 0.46, 0.60, 0.49), reading_order=2, content="图 6"),
        ],
    )
    figs = {"f_mid": FigureAsset(block_id="f_mid", route="L2_svg", asset_path=str(svg_file))}
    typ_src = render_page_typst(ir_portrait, figs, workdir=tmp_path / "p_port")
    assert "#align(center)[" in typ_src
    assert 'width: 100%' not in typ_src.split("f_mid")[0].split("#image")[-1] if "#image" in typ_src else True
    # Confirm proportional width < 75% (not 100% full-page bloat)
    import re
    m = re.search(r'#image\("typst_assets/f_mid\.svg",\s*width:\s*(\d+(?:\.\d+)?)%\)', typ_src)
    assert m is not None and float(m.group(1)) <= 65.0, f"Expected proportional figure width <=65%, got: {typ_src}"

    # 2) Landscape 2-column exam sheet (aspect_ratio=1.34) with a very wide equation in left column
    land_blocks = [
        Block(id="lh", type="title", bbox_norm=(0.05, 0.05, 0.45, 0.09), reading_order=0, content="2018-2019 大学物理(B)答案", align="center"),
        Block(
            id="l_eq",
            type="display_math",
            bbox_norm=(0.04, 0.14, 0.46, 0.20),
            reading_order=1,
            latex=r"B = B_1 + B_2 + B_3 = -\frac{\mu_0 I}{4R}i - \frac{\mu_0 I}{4\pi R}k - \frac{\mu_0 I}{4\pi R}k = -\frac{\mu_0 I}{4R}i - \frac{\mu_0 I}{2\pi R}k",
            equation_number="(3分)",
        ),
        Block(id="l2", type="paragraph", bbox_norm=(0.04, 0.24, 0.46, 0.38), reading_order=2, content="左栏第2题推导过程。"),
        Block(id="l3", type="paragraph", bbox_norm=(0.04, 0.42, 0.46, 0.56), reading_order=3, content="左栏第3题推导过程。"),
        Block(id="l4", type="paragraph", bbox_norm=(0.04, 0.60, 0.46, 0.74), reading_order=4, content="左栏第4题推导过程。"),
        Block(id="r1", type="paragraph", bbox_norm=(0.54, 0.10, 0.96, 0.24), reading_order=5, content="右栏第1段互感系数推导。"),
        Block(id="r2", type="paragraph", bbox_norm=(0.54, 0.28, 0.96, 0.42), reading_order=6, content="右栏第2段感应电动势。"),
        Block(id="r3", type="paragraph", bbox_norm=(0.54, 0.46, 0.96, 0.60), reading_order=7, content="右栏第3段薄膜干涉条件。"),
        Block(id="r4", type="paragraph", bbox_norm=(0.54, 0.64, 0.96, 0.78), reading_order=8, content="右栏第4段可见光增强波长。"),
    ]
    ir_land = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=2608, height_px=1943, aspect_ratio=2608 / 1943),
        blocks=land_blocks,
    )
    cfg = FullCRConfig.from_env(offline=True)
    _, land_pdf, _ = run_stage5(ir_land, {}, tmp_path / "p_land", cfg)
    with pymupdf.open(land_pdf) as doc:
        assert doc.page_count == 1
        rect = doc[0].rect
        assert rect.width > rect.height and rect.width >= 850.0, f"Expected landscape A3/A4 width >=850pt, got {rect.width}x{rect.height}"


def test_solve_layout_bands_keeps_inline_prose_and_equation_in_reading_order_not_side_by_side() -> None:
    """Regression (phys_p71_land): short prose + same-line display_math must NOT merge into a cross-row side_by_side grid or invert reading order."""
    blocks = [
        Block(id="b_039", type="paragraph", bbox_norm=(0.522, 0.517, 0.592, 0.534), reading_order=0, content="所以总光程差为"),
        Block(id="b_040", type="display_math", bbox_norm=(0.705, 0.516, 0.970, 0.541), reading_order=1, latex=r"\delta = 2 e n_2", equation_number="(2 分)"),
        Block(id="b_041", type="paragraph", bbox_norm=(0.522, 0.551, 0.651, 0.568), reading_order=2, content=r"由干涉加强条件 $\delta = k\lambda$，可得"),
        Block(id="b_042", type="display_math", bbox_norm=(0.707, 0.549, 0.796, 0.572), reading_order=3, latex=r"2 e n_2 = k \lambda"),
        Block(id="b_043", type="paragraph", bbox_norm=(0.522, 0.588, 0.629, 0.605), reading_order=4, content="由此得薄膜的可能厚度为"),
        Block(id="b_045", type="display_math", bbox_norm=(0.695, 0.582, 0.973, 0.621), reading_order=5, latex=r"e = \frac{k\lambda}{2 n_2}", equation_number="(1 分)"),
    ]
    bands = solve_layout_bands(blocks, allow_multi_column=False)
    assert all(b["kind"] == "flow" for b in bands), f"Unexpected side_by_side bands: {bands}"
    ordered_ids = [blk.id for band in bands for blk in band["blocks"]]
    assert ordered_ids == ["b_039", "b_040", "b_041", "b_042", "b_043", "b_045"]


def test_latex_to_typst_math_normalizes_mineru_spaced_numbers_units_cjk_and_boxed(tmp_path: Path) -> None:
    """MinerU 4.x spaced math tokens (5 5 2, 1 . 3 8, \\mathrm{n m}, n_{空 气}) and \\boxed{...} must normalize and compile cleanly."""
    assert "552" in latex_to_typst_math(r"5 5 2 \times 1 0 ^ {-9}")
    assert "10^(-9)" in latex_to_typst_math(r"5 5 2 \times 1 0 ^ {-9}")
    assert "1.38^2" in latex_to_typst_math(r"1 . 3 8 ^ {2}")
    assert '"nm"' in latex_to_typst_math(r"\mathrm{n m}")
    assert '"BEQ"' in latex_to_typst_math(r"U_{\mathrm{B E Q}}")
    cjk_typ = latex_to_typst_math(r"n _ {空 气} < n _ {玻 璃}")
    assert "空气" in cjk_typ and "玻璃" in cjk_typ

    boxed_typ = latex_to_typst_math(r"\boxed{U = I R}")
    assert "boxed" not in boxed_typ

    # Compile a real Typst page containing all normalized expressions
    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=1000, height_px=1400, aspect_ratio=1000 / 1400),
        blocks=[
            Block(id="m1", type="display_math", bbox_norm=(0.1, 0.1, 0.9, 0.2), reading_order=0, latex=r"e = \frac{5 5 2 \times 1 0 ^ {-9}}{1 . 3 8 ^ {2}} = 2 3 3 \mathrm{n m}"),
            Block(id="m2", type="display_math", bbox_norm=(0.1, 0.25, 0.9, 0.35), reading_order=1, latex=r"\boxed{U_{\mathrm{B E Q}} = 0.7 \mathrm{V}}"),
            Block(id="m3", type="paragraph", bbox_norm=(0.1, 0.4, 0.9, 0.5), reading_order=2, content=r"因为 $n _ {空 气} < n _ {玻 璃}$，成立。"),
        ],
    )
    cfg = FullCRConfig.from_env(offline=True)
    _, pdf_path, _ = run_stage5(ir, {}, tmp_path / "math_norm", cfg)
    with pymupdf.open(pdf_path) as doc:
        txt = doc[0].get_text()
        assert "552" in txt and "1.38" in txt and "233" in txt


def test_l3_cetz_code_with_inline_import_deduplicates_imports_to_file_top() -> None:
    """When Flash returns L3_cetz code with a leading #import, render_page_typst must hoist/deduplicate it rather than nesting #import inside align(center)[...]."""
    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=800, height_px=1120, aspect_ratio=800 / 1120),
        blocks=[Block(id="f1", type="figure", bbox_norm=(0.1, 0.1, 0.9, 0.4), reading_order=0)],
    )
    figs = {
        "f1": FigureAsset(
            block_id="f1",
            route="L3_cetz",
            code='#import "@preview/cetz:0.3.4"\n#cetz.canvas({ import cetz.draw: *; rect((0,0),(2,1)) })',
        )
    }
    typ = render_page_typst(ir, figs)
    assert typ.count('#import "@preview/cetz:0.3.4"') == 1
    assert 'align(center)[#import' not in typ


def test_centered_figure_anchor_x_pt_matches_actual_centered_image_left_edge(tmp_path: Path) -> None:
    """Centered narrow figures must report x_pt at the actual centered image left edge (not the column left margin)."""
    svg_file = tmp_path / "narrow.svg"
    svg_file.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="120" viewBox="0 0 200 120">'
        '<rect x="5" y="5" width="190" height="110" fill="none" stroke="#000" stroke-width="2"/>'
        "</svg>",
        encoding="utf-8",
    )
    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=1000, height_px=1400, aspect_ratio=1000 / 1400),
        blocks=[
            Block(id="f_center", type="figure", bbox_norm=(0.30, 0.20, 0.70, 0.40), reading_order=0),
        ],
    )
    figs = {"f_center": FigureAsset(block_id="f_center", route="L2_svg", asset_path=str(svg_file))}
    cfg = FullCRConfig.from_env(offline=True)
    _, pdf_path, anchors = run_stage5(ir, figs, tmp_path / "center_anchor", cfg)

    anc = next(a for a in anchors if a.block_id == "f_center")
    with pymupdf.open(pdf_path) as doc:
        page_w = doc[0].rect.width
    assert anc.width_pt is not None and anc.width_pt < page_w * 0.6
    expected_left_x = (page_w - anc.width_pt) * 0.5
    assert abs(anc.x_pt - expected_left_x) <= 10.0, f"Expected centered x_pt ~{expected_left_x:.1f}, got {anc.x_pt:.1f}"





