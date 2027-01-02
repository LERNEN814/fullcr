from pathlib import Path

from fullcr.config import FullCRConfig
from fullcr.schema import PageIR
from fullcr.stages.s2_parse import (
    ParserBackend,
    mineru_middle_json_to_page_ir,
    run_stage2,
)


def _sample_middle_json() -> dict:
    return {
        "pdf_info": [
            {
                "page_idx": 0,
                "page_size": [1000, 1400],
                "discarded_blocks": [
                    {
                        "type": "header",
                        "bbox": [520, 30, 920, 62],
                        "lines": [
                            {"spans": [{"type": "text", "content": "17.5 正弦稳态下均匀传输线上的行波"}]}
                        ],
                    },
                    {
                        "type": "footer",
                        "bbox": [870, 1340, 930, 1375],
                        "lines": [{"spans": [{"type": "text", "content": "233"}]}],
                    },
                ],
                "para_blocks": [
                    {
                        "type": "text",
                        "bbox": [110, 120, 910, 210],
                        "lines": [
                            {
                                "spans": [
                                    {"type": "text", "content": "设传输线终端所接的负载阻抗为 "},
                                    {"type": "inline_equation", "content": "Z_2"},
                                    {"type": "text", "content": "，如图 17-9 所示，则有"},
                                ]
                            }
                        ],
                    },
                    {
                        "type": "interline_equation",
                        "bbox": [150, 240, 900, 310],
                        "lines": [
                            {
                                "spans": [
                                    {
                                        "type": "interline_equation",
                                        "content": r"\dot{U} = \frac{1}{2}(\dot{U}_1 + Z_c \dot{I}_1)\mathrm{e}^{-\gamma x} + \dot{U}^- \tag{17-41a}",
                                    }
                                ]
                            }
                        ],
                    },
                    {
                        "type": "image",
                        "bbox": [600, 560, 920, 820],
                        "blocks": [
                            {
                                "type": "image_body",
                                "bbox": [605, 565, 915, 760],
                                "lines": [],
                            },
                            {
                                "type": "image_caption",
                                "bbox": [610, 768, 910, 815],
                                "lines": [
                                    {"spans": [{"type": "text", "content": "图 17-9 终端接负载阻抗 Z_2 的传输线"}]}
                                ],
                            },
                        ],
                    },
                    # Stray OCR text overlapping 90%+ inside image_body bbox
                    {
                        "type": "text",
                        "bbox": [820, 620, 860, 650],
                        "lines": [{"spans": [{"type": "text", "content": "Z_2"}]}],
                    },
                    # Isolated margin handwriting candidate outside main body left edge
                    {
                        "type": "text",
                        "bbox": [12, 460, 72, 505],
                        "lines": [{"spans": [{"type": "text", "content": "注意符号"}]}],
                    },
                    {
                        "type": "table",
                        "bbox": [110, 900, 900, 1120],
                        "blocks": [
                            {
                                "type": "table_body",
                                "bbox": [110, 900, 900, 1120],
                                "lines": [
                                    {
                                        "spans": [
                                            {
                                                "type": "table",
                                                "html": '<table><tr><td colspan="2">参数</td></tr><tr><td rowspan="2">A</td><td>1</td></tr><tr><td>2</td></tr></table>',
                                            }
                                        ]
                                    }
                                ],
                            }
                        ],
                    },
                ],
            }
        ]
    }


def test_preserves_header_footer_and_page_number_blocks() -> None:
    ir = mineru_middle_json_to_page_ir(_sample_middle_json(), page_size=(1000, 1400))
    types = [b.type for b in ir.blocks]
    assert "header" in types
    assert "page_number" in types
    header = next(b for b in ir.blocks if b.type == "header")
    page_num = next(b for b in ir.blocks if b.type == "page_number")
    assert "17.5" in header.content
    assert page_num.content.strip() == "233"


def test_binds_figure_and_caption_and_suppresses_in_figure_text() -> None:
    ir = mineru_middle_json_to_page_ir(_sample_middle_json(), page_size=(1000, 1400))
    fig = next(b for b in ir.blocks if b.type == "figure")
    cap = next(b for b in ir.blocks if b.type == "figure_caption")
    assert fig.caption_block_id == cap.id
    assert "图 17-9" in cap.content

    body_texts = [b.content for b in ir.blocks if b.type == "paragraph"]
    assert all(t.strip() != "Z_2" for t in body_texts)
    assert len(fig.in_figure_spans) == 1
    assert fig.in_figure_spans[0].text == "Z_2"
    rx0, ry0, rx1, ry1 = fig.in_figure_spans[0].bbox_rel
    assert 0.0 <= rx0 < rx1 <= 1.0 and 0.0 <= ry0 < ry1 <= 1.0


def test_extracts_right_aligned_equation_number_and_latex() -> None:
    ir = mineru_middle_json_to_page_ir(_sample_middle_json(), page_size=(1000, 1400))
    eq = next(b for b in ir.blocks if b.type == "display_math")
    assert eq.equation_number == "(17-41a)"
    assert eq.latex is not None
    assert r"\dot{U}" in eq.latex
    assert r"\tag{" not in eq.latex


def test_flags_isolated_margin_block_as_margin_candidate() -> None:
    ir = mineru_middle_json_to_page_ir(_sample_middle_json(), page_size=(1000, 1400))
    margin_blocks = [b for b in ir.blocks if b.is_margin_candidate]
    assert len(margin_blocks) == 1
    assert "注意符号" in margin_blocks[0].content


def test_preserves_html_table_block() -> None:
    ir = mineru_middle_json_to_page_ir(_sample_middle_json(), page_size=(1000, 1400))
    tbl = next(b for b in ir.blocks if b.type == "table")
    assert tbl.html_table is not None
    assert 'colspan="2"' in tbl.html_table
    assert 'rowspan="2"' in tbl.html_table


def test_run_stage2_uses_custom_backend_and_writes_page_ir(tmp_path: Path) -> None:
    class DummyBackend(ParserBackend):
        def parse_page(self, clean_page_path: Path, workdir: Path, page_idx: int = 0) -> PageIR:
            return mineru_middle_json_to_page_ir(_sample_middle_json(), page_size=(1000, 1400), page_idx=page_idx)

    dummy_img = tmp_path / "clean_page.png"
    dummy_img.write_bytes(b"fake")
    cfg = FullCRConfig.from_env(offline=True)
    ir = run_stage2(dummy_img, tmp_path / "work", cfg, backend=DummyBackend())
    ir_file = tmp_path / "work" / "page_ir.json"
    assert ir_file.exists()
    loaded = PageIR.model_validate_json(ir_file.read_text(encoding="utf-8"))
    assert len(loaded.blocks) == len(ir.blocks)


def test_preserves_pseudocode_newlines_and_bilingual_word_spaces() -> None:
    """Critical #5: pseudocode keeps newlines/indentation; wrapped English words keep separating space."""
    middle = {
        "pdf_info": [
            {
                "page_idx": 0,
                "page_size": [1000, 1400],
                "discarded_blocks": [],
                "para_blocks": [
                    {
                        "type": "text",
                        "bbox": [100, 100, 900, 180],
                        "lines": [
                            {"spans": [{"type": "text", "content": "reflection"}]},
                            {"spans": [{"type": "text", "content": "coefficient is defined"}]},
                        ],
                    },
                    {
                        "type": "code",
                        "bbox": [100, 220, 900, 360],
                        "lines": [
                            {"spans": [{"type": "text", "content": "for i = 1 to n:"}]},
                            {"spans": [{"type": "text", "content": "    sum <- sum + i"}]},
                        ],
                    },
                ],
            }
        ]
    }
    ir = mineru_middle_json_to_page_ir(middle, page_size=(1000, 1400))
    para = next(b for b in ir.blocks if b.type == "paragraph")
    code = next(b for b in ir.blocks if b.type == "pseudocode")
    assert "reflection coefficient" in para.content
    assert code.content == "for i = 1 to n:\n    sum <- sum + i"


def test_captures_in_figure_math_merges_sibling_eqnum_ignores_midpage_discard_and_nested_list() -> None:
    """Important #4: MinerU edge cases (in-figure math, sibling eq tag, mid-page noise, nested list, 2-col order)."""
    middle = {
        "pdf_info": [
            {
                "page_idx": 0,
                "page_size": [1000, 1400],
                "discarded_blocks": [
                    # Mid-page watermark/stamp should NOT become a footer
                    {
                        "type": "stamp",
                        "bbox": [400, 650, 600, 720],
                        "lines": [{"spans": [{"type": "text", "content": "图书馆藏章"}]}],
                    }
                ],
                "para_blocks": [
                    {
                        "type": "image",
                        "bbox": [600, 400, 920, 620],
                        "blocks": [{"type": "image_body", "bbox": [600, 400, 920, 620], "lines": []}],
                    },
                    # Math label inside figure bbox must NOT leak as display_math
                    {
                        "type": "interline_equation",
                        "bbox": [700, 460, 780, 510],
                        "lines": [{"spans": [{"type": "interline_equation", "content": r"\dot{U}(x)"}]}],
                    },
                    # Equation without \tag + sibling right-edge tag block
                    {
                        "type": "interline_equation",
                        "bbox": [200, 200, 720, 260],
                        "lines": [{"spans": [{"type": "interline_equation", "content": r"\dot{U}_2 = \dot{I}_2 Z_2"}]}],
                    },
                    {
                        "type": "text",
                        "bbox": [820, 210, 920, 250],
                        "lines": [{"spans": [{"type": "text", "content": "(17-44)"}]}],
                    },
                    # Nested list block (MinerU 2.x structure)
                    {
                        "type": "list",
                        "bbox": [100, 760, 900, 880],
                        "blocks": [
                            {"type": "text", "bbox": [100, 760, 900, 810], "lines": [{"spans": [{"type": "text", "content": "1. 第一项"}]}]},
                            {"type": "text", "bbox": [100, 820, 900, 880], "lines": [{"spans": [{"type": "text", "content": "2. 第二项"}]}]},
                        ],
                    },
                ],
            }
        ]
    }
    ir = mineru_middle_json_to_page_ir(middle, page_size=(1000, 1400))
    assert not any(b.type == "footer" and "藏章" in b.content for b in ir.blocks)
    eqs = [b for b in ir.blocks if b.type == "display_math"]
    assert len(eqs) == 1
    assert eqs[0].equation_number == "(17-44)"
    assert not any(b.type == "paragraph" and b.content.strip() == "(17-44)" for b in ir.blocks)
    fig = next(b for b in ir.blocks if b.type == "figure")
    assert any(r"\dot{U}(x)" in s.text for s in fig.in_figure_spans)
    assert any("第一项" in b.content for b in ir.blocks)


def test_converts_mineru_v4_docvortex_middle_json_schema() -> None:
    """MinerU 4.x emits docvortex.middle v2.0 with normalized bboxes and typed InlineSpans."""
    v4_middle = {
        "schema": "docvortex.middle",
        "schema_version": "2.0",
        "is_full_document": True,
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "header",
                        "index": 0,
                        "bbox": [0.52, 0.02, 0.94, 0.05],
                        "content": [{"type": "text", "content": "17.5 正弦稳态下均匀传输线上的行波"}],
                    },
                    {
                        "type": "text",
                        "index": 1,
                        "bbox": [0.08, 0.08, 0.92, 0.16],
                        "content": [
                            {"type": "text", "content": "负载阻抗为"},
                            {"type": "equation_inline", "content": "Z_2"},
                            {"type": "text", "content": "，如图 17-9 所示。"},
                        ],
                    },
                    {
                        "type": "equation",
                        "index": 2,
                        "bbox": [0.15, 0.18, 0.78, 0.25],
                        "content": r"\dot{U}_2 = \dot{I}_2 Z_2",
                    },
                    {
                        "type": "text",
                        "index": 3,
                        "bbox": [0.82, 0.19, 0.93, 0.24],
                        "content": [{"type": "text", "content": "(17-44)"}],
                    },
                    {
                        "type": "image",
                        "index": 4,
                        "bbox": [0.62, 0.55, 0.94, 0.72],
                        "content": [
                            {"type": "image_body", "index": 4, "bbox": [0.62, 0.55, 0.94, 0.67], "content": ""},
                            {
                                "type": "image_caption",
                                "index": 5,
                                "bbox": [0.62, 0.68, 0.94, 0.72],
                                "content": [
                                    {"type": "text", "content": "图 17-9 终端接负载阻抗 "},
                                    {"type": "equation_inline", "content": "Z_2"},
                                    {"type": "text", "content": " 的传输线"},
                                ],
                            },
                        ],
                    },
                    {
                        "type": "table",
                        "index": 6,
                        "bbox": [0.10, 0.74, 0.90, 0.85],
                        "content": [
                            {
                                "type": "table_body",
                                "index": 6,
                                "bbox": [0.10, 0.74, 0.90, 0.85],
                                "content": '<table><tr><td colspan="2">阻抗</td></tr></table>',
                            }
                        ],
                    },
                    {
                        "type": "code",
                        "index": 7,
                        "sub_type": "code",
                        "guess_lang": "python",
                        "bbox": [0.10, 0.86, 0.90, 0.92],
                        "content": [
                            {
                                "type": "code_body",
                                "index": 7,
                                "bbox": [0.10, 0.86, 0.90, 0.92],
                                "content": "for i in range(n):\n    x += i",
                            }
                        ],
                    },
                    {
                        "type": "aside_text",
                        "index": 8,
                        "bbox": [0.01, 0.30, 0.07, 0.38],
                        "content": [{"type": "text", "content": "考试必考"}],
                    },
                    {
                        "type": "page_number",
                        "index": 9,
                        "bbox": [0.88, 0.95, 0.95, 0.98],
                        "content": [{"type": "text", "content": "233"}],
                    },
                ],
            }
        ],
    }

    ir = mineru_middle_json_to_page_ir(v4_middle, page_size=(650, 1024))
    types = [b.type for b in ir.blocks]
    assert "header" in types
    assert "page_number" in types
    assert "display_math" in types
    assert "figure" in types
    assert "figure_caption" in types
    assert "table" in types
    assert "pseudocode" in types

    para = next(b for b in ir.blocks if b.type == "paragraph" and not b.is_margin_candidate)
    assert "$Z_2$" in para.content
    eq = next(b for b in ir.blocks if b.type == "display_math")
    assert eq.equation_number == "(17-44)"
    assert r"\dot{U}_2" in (eq.latex or "")
    fig = next(b for b in ir.blocks if b.type == "figure")
    cap = next(b for b in ir.blocks if b.type == "figure_caption")
    assert fig.caption_block_id == cap.id
    assert "$Z_2$" in cap.content
    tbl = next(b for b in ir.blocks if b.type == "table")
    assert 'colspan="2"' in (tbl.html_table or "")
    code = next(b for b in ir.blocks if b.type == "pseudocode")
    assert "for i in range(n):\n    x += i" == code.content
    aside = next(b for b in ir.blocks if b.is_margin_candidate)
    assert "考试必考" in aside.content
    pnum = next(b for b in ir.blocks if b.type == "page_number")
    assert pnum.content == "233"


def test_binds_standalone_caption_below_uncaptioned_image_and_expands_eq_bbox() -> None:
    """Real MinerU 4.x emits '图 17-9 ...' as a standalone text block below image_body, and '(17-44)' beside equation."""
    v4_middle = {
        "schema": "docvortex.middle",
        "schema_version": "2.0",
        "is_full_document": True,
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "equation",
                        "index": 0,
                        "bbox": [0.29, 0.635, 0.40, 0.660],
                        "content": r"\dot{U}_2 = \dot{I}_2 Z_2",
                    },
                    {
                        "type": "text",
                        "index": 1,
                        "bbox": [0.555, 0.640, 0.631, 0.657],
                        "content": [{"type": "text", "content": "(17-44)"}],
                    },
                    {
                        "type": "image",
                        "index": 2,
                        "bbox": [0.647, 0.534, 0.895, 0.640],
                        "content": [
                            {"type": "image_body", "index": 2, "bbox": [0.647, 0.534, 0.895, 0.640], "content": ""}
                        ],
                    },
                    {
                        "type": "text",
                        "index": 3,
                        "bbox": [0.662, 0.645, 0.880, 0.684],
                        "content": [
                            {"type": "text", "content": "图 17-9 终端接负载阻抗\n"},
                            {"type": "equation_inline", "content": "Z_2"},
                            {"type": "text", "content": " 的传输线"},
                        ],
                    },
                ],
            }
        ],
    }
    ir = mineru_middle_json_to_page_ir(v4_middle, page_size=(650, 1024))
    eq = next(b for b in ir.blocks if b.type == "display_math")
    assert eq.equation_number == "(17-44)"
    assert eq.bbox_norm[2] >= 0.63

    fig = next(b for b in ir.blocks if b.type == "figure")
    cap = next(b for b in ir.blocks if b.type == "figure_caption")
    assert fig.caption_block_id == cap.id
    assert "\n" not in cap.content
    assert "图 17-9" in cap.content and "$Z_2$" in cap.content


def test_filters_uncaptioned_tiny_page_edge_artifact_figures() -> None:
    """Tiny uncaptioned edge slivers (bookmarks/desk corners touching page border) must be dropped, keeping real figures."""
    v4_middle = {
        "schema": "docvortex.middle",
        "schema_version": "2.0",
        "is_full_document": True,
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "image",
                        "index": 0,
                        "bbox": [0.645, 0.534, 0.882, 0.633],
                        "content": [
                            {"type": "image_body", "index": 0, "bbox": [0.645, 0.534, 0.882, 0.633], "content": ""}
                        ],
                    },
                    {
                        "type": "image",
                        "index": 1,
                        "bbox": [0.936, 0.555, 0.993, 0.645],
                        "content": [
                            {"type": "image_body", "index": 1, "bbox": [0.936, 0.555, 0.993, 0.645], "content": ""}
                        ],
                    },
                ],
            }
        ],
    }
    ir = mineru_middle_json_to_page_ir(v4_middle, page_size=(816, 1122))
    figs = [b for b in ir.blocks if b.type == "figure"]
    assert len(figs) == 1
    assert figs[0].bbox_norm[0] < 0.70


def test_centered_title_sets_center_align_while_left_heading_stays_left() -> None:
    """Centered exam headers (e.g. x=0.22..0.78) must receive align='center'; left-flush section headings stay left."""
    v4_middle = {
        "schema": "docvortex.middle",
        "schema_version": "2.0",
        "is_full_document": True,
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "doc_title",
                        "index": 0,
                        "bbox": [0.22, 0.06, 0.78, 0.10],
                        "content": [{"type": "text", "content": "《模拟电子技术基础》期末考试 A 卷"}],
                    },
                    {
                        "type": "paragraph_title",
                        "index": 1,
                        "bbox": [0.08, 0.16, 0.45, 0.19],
                        "content": [{"type": "text", "content": "一、填空题（每空 1 分）"}],
                    },
                ],
            }
        ],
    }
    ir = mineru_middle_json_to_page_ir(v4_middle, page_size=(1000, 1400))
    titles = [b for b in ir.blocks if b.type == "title"]
    assert len(titles) == 2
    assert titles[0].align == "center"
    assert titles[1].align == "left"


def test_mineru_backend_batches_multiple_pages_in_one_subprocess_with_timeout(tmp_path: Path, monkeypatch) -> None:
    """MinerUBackend.parse_pages must invoke _mineru_worker once with --manifest and a subprocess timeout."""
    import json
    import subprocess

    import cv2
    import numpy as np

    from fullcr.stages.s2_parse import MinerUBackend

    p1 = tmp_path / "p1.png"
    p2 = tmp_path / "p2.png"
    for p in (p1, p2):
        cv2.imwrite(str(p), np.full((200, 150, 3), 255, dtype=np.uint8))

    invocations: list[dict] = []

    def fake_run(cmd, **kwargs):
        invocations.append({"cmd": list(cmd), "timeout": kwargs.get("timeout")})
        assert "--manifest" in cmd
        manifest_path = Path(cmd[cmd.index("--manifest") + 1])
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in entries:
            out_p = Path(entry["output_json"])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                json.dumps({"schema": "docvortex.middle", "pages": [{"page_idx": 0, "blocks": []}]}),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("fullcr.stages.s2_parse.subprocess.run", fake_run)
    cfg = FullCRConfig.from_env(offline=True)
    backend = MinerUBackend(cfg)
    irs = backend.parse_pages([(p1, tmp_path / "w1", 0), (p2, tmp_path / "w2", 1)])
    assert len(irs) == 2
    assert len(invocations) == 1
    assert invocations[0]["timeout"] is not None and invocations[0]["timeout"] >= 60



def test_binds_exam_style_caption_like_problem_solution_figure() -> None:
    """Exam captions such as '第2题解图', '题3图', '附图1' directly below a figure must bind as figure_caption."""
    v4_middle = {
        "schema": "docvortex.middle",
        "schema_version": "2.0",
        "is_full_document": True,
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "image",
                        "index": 0,
                        "bbox": [0.374, 0.506, 0.468, 0.641],
                        "content": [
                            {"type": "image_body", "index": 0, "bbox": [0.374, 0.506, 0.468, 0.641], "content": ""}
                        ],
                    },
                    {
                        "type": "text",
                        "index": 1,
                        "bbox": [0.400, 0.647, 0.453, 0.661],
                        "content": [{"type": "text", "content": "第2题解图"}],
                    },
                    {
                        "type": "image",
                        "index": 2,
                        "bbox": [0.60, 0.20, 0.85, 0.35],
                        "content": [
                            {"type": "image_body", "index": 2, "bbox": [0.60, 0.20, 0.85, 0.35], "content": ""}
                        ],
                    },
                    {
                        "type": "text",
                        "index": 3,
                        "bbox": [0.68, 0.355, 0.78, 0.375],
                        "content": [{"type": "text", "content": "附图 1"}],
                    },
                ],
            }
        ],
    }
    ir = mineru_middle_json_to_page_ir(v4_middle, page_size=(2608, 1943))
    figs = [b for b in ir.blocks if b.type == "figure"]
    caps = {b.id: b for b in ir.blocks if b.type == "figure_caption"}
    assert len(figs) == 2
    assert len(caps) == 2
    assert all(f.caption_block_id in caps for f in figs)
    assert {"第2题解图", "附图 1"} == {c.content for c in caps.values()}






