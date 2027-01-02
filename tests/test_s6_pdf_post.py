from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from fullcr.schema import (
    AnchorCoord,
    ContentAnnotation,
    FigureAsset,
    FigureLabel,
    QAResult,
    ReaderNote,
)
from fullcr.stages.s6_pdf_post import (
    inject_pdf_annotations,
    merge_pdfs,
    render_diff_preview,
    run_stage6,
)


def _make_blank_pdf(path: Path, width: float = 524.0, height: float = 737.0) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=height)
    page.insert_text((60, 100), "Sample textbook content")
    doc.save(path)
    doc.close()
    return path


def test_injects_dual_track_annotations_with_distinct_authors_icons_and_colors(tmp_path: Path) -> None:
    src_pdf = _make_blank_pdf(tmp_path / "raw.pdf")
    out_pdf = tmp_path / "annotated.pdf"
    qa = QAResult(
        content_annotations=[
            ContentAnnotation(
                target_block_id="b_eq1",
                category="ink_obscured",
                note="此处符号被黑笔涂改；按式(17-43)推导应为减号。",
            )
        ],
        reader_notes=[
            ReaderNote(
                nearest_block_id="b_eq1",
                side="left",
                transcribed_note="复习重点：注意参考方向",
            )
        ],
    )
    anchors = [AnchorCoord(block_id="b_eq1", page=1, x_pt=80.0, y_pt=220.0)]

    inject_pdf_annotations(src_pdf, out_pdf, qa, anchors)
    with pymupdf.open(out_pdf) as doc:
        page = doc[0]
        annots = list(page.annots())
        assert len(annots) == 2
        by_author = {a.info.get("title", ""): a for a in annots}
        assert "FullCR QA" in by_author
        assert "Reader Note" in by_author

        qa_a = by_author["FullCR QA"]
        rn_a = by_author["Reader Note"]
        assert qa_a.info.get("name") == "Comment"
        assert rn_a.info.get("name") == "Note"
        # QA sits in right margin, left Reader Note sits in left margin
        assert qa_a.rect.x0 > 460.0
        assert rn_a.rect.x0 < 50.0
        # Distinct stroke colors (amber vs blue)
        assert qa_a.colors["stroke"] != rn_a.colors["stroke"]
        # Important #1: Zero print pollution -> PDF_ANNOT_IS_PRINT must be cleared
        assert (qa_a.flags & pymupdf.PDF_ANNOT_IS_PRINT) == 0
        assert (rn_a.flags & pymupdf.PDF_ANNOT_IS_PRINT) == 0


def test_deoverlaps_stacked_annotations_by_at_least_16pt_and_handles_missing_anchor(tmp_path: Path) -> None:
    src_pdf = _make_blank_pdf(tmp_path / "raw.pdf")
    out_pdf = tmp_path / "stacked.pdf"
    qa = QAResult(
        content_annotations=[
            ContentAnnotation(target_block_id="b_eq1", category="ink_obscured", note="批注1"),
            ContentAnnotation(target_block_id="b_eq1", category="formula_consistency", note="批注2"),
            ContentAnnotation(target_block_id="b_eq1", category="possible_erratum", note="批注3"),
            ContentAnnotation(target_block_id="b_missing", category="terminology_or_ref", note="缺失锚点批注4"),
        ],
        reader_notes=[],
    )
    anchors = [AnchorCoord(block_id="b_eq1", page=1, x_pt=80.0, y_pt=200.0)]

    inject_pdf_annotations(src_pdf, out_pdf, qa, anchors)
    with pymupdf.open(out_pdf) as doc:
        page = doc[0]
        page_h = page.rect.height
        annots = list(page.annots())
        assert len(annots) == 4
        ys = sorted(a.rect.y0 for a in annots)
        assert all(0 <= y <= page_h - 10 for y in ys)
        for y_a, y_b in pairwise(ys):
            assert (y_b - y_a) >= 16.0 - 0.5


def test_l2_raster_figure_adds_invisible_searchable_text_layer(tmp_path: Path) -> None:
    src_pdf = _make_blank_pdf(tmp_path / "raw.pdf")
    out_pdf = tmp_path / "searchable.pdf"
    figures = {
        "fig_1": FigureAsset(
            block_id="fig_1",
            route="L2_raster",
            asset_path=str(tmp_path / "fig.png"),
            in_figure_labels=[FigureLabel(text="R1=10k", bbox_rel=(0.2, 0.3, 0.5, 0.45))],
        )
    }
    anchors = [
        AnchorCoord(block_id="fig_1", page=1, x_pt=300.0, y_pt=200.0, width_pt=180.0, height_pt=120.0)
    ]

    inject_pdf_annotations(src_pdf, out_pdf, QAResult(), anchors, figures=figures)
    with pymupdf.open(out_pdf) as doc:
        hits = doc[0].search_for("R1=10k")
        assert len(hits) >= 1
        assert 300.0 <= hits[0].x0 <= 480.0
        assert 200.0 <= hits[0].y0 <= 320.0


def test_render_diff_preview_outputs_side_by_side_image(tmp_path: Path) -> None:
    pdf = _make_blank_pdf(tmp_path / "final.pdf")
    orig = np.full((700, 500, 3), 235, dtype=np.uint8)
    orig_path = tmp_path / "dewarped_orig.png"
    cv2.imwrite(str(orig_path), orig)

    diff_path = render_diff_preview(orig_path, pdf, tmp_path / "diff_preview.png")
    assert diff_path.exists()
    diff_img = cv2.imread(str(diff_path))
    assert diff_img is not None
    assert diff_img.shape[0] == orig.shape[0]
    assert diff_img.shape[1] >= int(orig.shape[1] * 1.8)


def test_merge_pdfs_and_run_stage6(tmp_path: Path) -> None:
    p1 = _make_blank_pdf(tmp_path / "p1.pdf")
    p2 = _make_blank_pdf(tmp_path / "p2.pdf")
    orig = np.full((600, 420, 3), 240, dtype=np.uint8)
    orig_path = tmp_path / "orig.png"
    cv2.imwrite(str(orig_path), orig)

    qa1 = QAResult(
        content_annotations=[ContentAnnotation(target_block_id="b1", category="ink_obscured", note="页1批注")]
    )
    qa2 = QAResult(
        content_annotations=[ContentAnnotation(target_block_id="b2", category="possible_erratum", note="页2批注")]
    )
    f1, d1 = run_stage6(p1, orig_path, qa1, [AnchorCoord(block_id="b1", page=1, x_pt=60, y_pt=120)], {}, tmp_path / "w1")
    f2, d2 = run_stage6(p2, orig_path, qa2, [AnchorCoord(block_id="b2", page=1, x_pt=60, y_pt=120)], {}, tmp_path / "w2")
    assert d1.exists() and d2.exists()

    merged = merge_pdfs([f1, f2], tmp_path / "merged.pdf")
    with pymupdf.open(merged) as doc:
        assert doc.page_count == 2
        page0, page1 = doc[0], doc[1]
        assert len(list(page0.annots())) == 1
        assert len(list(page1.annots())) == 1
