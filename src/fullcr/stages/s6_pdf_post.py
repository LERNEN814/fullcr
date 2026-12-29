from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from fullcr.schema import AnchorCoord, FigureAsset, QAResult
from fullcr.stages.s1_restore import imread_unicode, imwrite_unicode


_QA_COLOR_AMBER = (0.95, 0.65, 0.10)
_READER_COLOR_BLUE = (0.15, 0.45, 0.90)
_MIN_Y_GAP_PT = 18.0

_CATEGORY_LABEL = {
    "ink_obscured": "笔迹遮挡",
    "formula_consistency": "公式核验",
    "possible_erratum": "疑似勘误",
    "terminology_or_ref": "术语/引用",
}


def _place_non_overlapping_y(desired_y: float, used_ys: list[float], page_h: float) -> float:
    lo, hi = 20.0, max(24.0, page_h - 24.0)
    y = max(lo, min(hi, desired_y))
    # Try nudging downward first, then upward if near bottom edge
    for step in range(40):
        cand = y + step * _MIN_Y_GAP_PT
        if cand <= hi and all(abs(cand - u) >= 16.5 for u in used_ys):
            used_ys.append(cand)
            return cand
    for step in range(1, 40):
        cand = y - step * _MIN_Y_GAP_PT
        if cand >= lo and all(abs(cand - u) >= 16.5 for u in used_ys):
            used_ys.append(cand)
            return cand
    used_ys.append(y)
    return y


def inject_pdf_annotations(
    pdf_path: Path,
    out_pdf_path: Path,
    qa_result: QAResult,
    anchors: list[AnchorCoord],
    figures: dict[str, FigureAsset] | None = None,
) -> Path:
    """Inject dual-track native PDF sticky notes and L2 raster invisible searchable text."""
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    anchor_map = {a.block_id: a for a in anchors}
    used_ys: dict[tuple[int, str], list[float]] = {}

    doc = pymupdf.open(pdf_path)
    try:
        if doc.page_count == 0:
            doc.save(out_pdf_path)
            return out_pdf_path

        # Track 1: Content-only QA annotations (right margin, amber Comment icon, author FullCR QA)
        for ann in qa_result.content_annotations:
            anchor = anchor_map.get(ann.target_block_id)
            page_idx = min(doc.page_count - 1, max(0, (anchor.page - 1) if anchor else 0))
            page = doc[page_idx]
            pw, ph = page.rect.width, page.rect.height

            slot = used_ys.setdefault((page_idx, "right"), [])
            desired_y = anchor.y_pt if anchor else 36.0
            y_pt = _place_non_overlapping_y(desired_y, slot, ph)
            x_pt = max(pw - 26.0, pw * 0.93)

            tag = _CATEGORY_LABEL.get(ann.category, ann.category)
            body = f"[{tag}] {ann.note}"
            pdf_annot = page.add_text_annot(pymupdf.Point(x_pt, y_pt), body, icon="Comment")
            pdf_annot.set_info(title="FullCR QA", subject=ann.category)
            pdf_annot.set_colors(stroke=_QA_COLOR_AMBER)
            pdf_annot.set_flags(pdf_annot.flags & ~pymupdf.PDF_ANNOT_IS_PRINT)
            pdf_annot.update()

        # Track 2: Preserved standalone reader margin notes (blue Note icon, author Reader Note)
        for rn in qa_result.reader_notes:
            anchor = anchor_map.get(rn.nearest_block_id)
            page_idx = min(doc.page_count - 1, max(0, (anchor.page - 1) if anchor else 0))
            page = doc[page_idx]
            pw, ph = page.rect.width, page.rect.height

            margin_side = "left" if rn.side == "left" else "right"
            slot = used_ys.setdefault((page_idx, margin_side), [])
            if rn.side == "top":
                desired_y = 24.0
            elif rn.side == "bottom":
                desired_y = ph - 36.0
            else:
                desired_y = anchor.y_pt if anchor else 48.0

            y_pt = _place_non_overlapping_y(desired_y, slot, ph)
            x_pt = 12.0 if margin_side == "left" else max(pw - 26.0, pw * 0.93)

            pdf_annot = page.add_text_annot(
                pymupdf.Point(x_pt, y_pt),
                rn.transcribed_note,
                icon="Note",
            )
            pdf_annot.set_info(title="Reader Note", subject="reader_note")
            pdf_annot.set_colors(stroke=_READER_COLOR_BLUE)
            pdf_annot.set_flags(pdf_annot.flags & ~pymupdf.PDF_ANNOT_IS_PRINT)
            pdf_annot.update()

        # L2 raster invisible searchable text overlay (render_mode=3)
        for block_id, fig in (figures or {}).items():
            if fig.route != "L2_raster" or not fig.in_figure_labels:
                continue
            anchor = anchor_map.get(block_id)
            if anchor is None or not anchor.width_pt or not anchor.height_pt:
                continue
            page_idx = min(doc.page_count - 1, max(0, anchor.page - 1))
            page = doc[page_idx]
            for lbl in fig.in_figure_labels:
                rx0, ry0, rx1, ry1 = lbl.bbox_rel
                lx = anchor.x_pt + rx0 * anchor.width_pt
                ly = anchor.y_pt + ry1 * anchor.height_pt
                font_pt = max(6.0, min(14.0, (ry1 - ry0) * anchor.height_pt * 0.85))
                has_cjk = any(ord(ch) > 127 for ch in lbl.text)
                page.insert_text(
                    pymupdf.Point(lx, ly),
                    lbl.text,
                    fontsize=font_pt,
                    fontname="china-ss" if has_cjk else "helv",
                    render_mode=3,
                )

        doc.save(out_pdf_path, garbage=3, deflate=True)
    finally:
        doc.close()
    return out_pdf_path


def render_diff_preview(
    dewarped_orig_path: Path,
    final_pdf_path: Path,
    out_png_path: Path,
) -> Path:
    """Render side-by-side comparison PNG: left = dewarped original, right = reconstructed vector PDF."""
    orig = imread_unicode(dewarped_orig_path)
    oh, ow = orig.shape[:2]

    with pymupdf.open(final_pdf_path) as doc:
        page = doc[0]
        zoom = max(1.0, oh / max(page.rect.height, 1.0))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        rendered_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        rendered_bgr = cv2.cvtColor(rendered_rgb[:, :, :3], cv2.COLOR_RGB2BGR)

    scale = oh / max(rendered_bgr.shape[0], 1)
    rw = max(1, int(round(rendered_bgr.shape[1] * scale)))
    rendered_resized = cv2.resize(rendered_bgr, (rw, oh), interpolation=cv2.INTER_AREA)

    divider = np.full((oh, 4, 3), 80, dtype=np.uint8)
    canvas = np.concatenate([orig, divider, rendered_resized], axis=1)
    imwrite_unicode(out_png_path, canvas)
    return out_png_path


def merge_pdfs(page_pdfs: list[Path], out_pdf_path: Path) -> Path:
    """Merge per-page annotated PDFs into a single multi-page PDF preserving all annotations."""
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    merged = pymupdf.open()
    try:
        for p in page_pdfs:
            with pymupdf.open(p) as src:
                merged.insert_pdf(src)
        merged.save(out_pdf_path, garbage=3, deflate=True)
    finally:
        merged.close()
    return out_pdf_path


def run_stage6(
    raw_pdf_path: Path,
    dewarped_orig_path: Path,
    qa_result: QAResult,
    anchors: list[AnchorCoord],
    figures: dict[str, FigureAsset],
    workdir: Path,
) -> tuple[Path, Path]:
    """Execute Stage 6 annotation injection and side-by-side visual diff preview."""
    workdir.mkdir(parents=True, exist_ok=True)
    final_pdf = inject_pdf_annotations(
        pdf_path=raw_pdf_path,
        out_pdf_path=workdir / "final.pdf",
        qa_result=qa_result,
        anchors=anchors,
        figures=figures,
    )
    diff_png = render_diff_preview(
        dewarped_orig_path=dewarped_orig_path,
        final_pdf_path=final_pdf,
        out_png_path=workdir / "diff_preview.png",
    )
    return final_pdf, diff_png
