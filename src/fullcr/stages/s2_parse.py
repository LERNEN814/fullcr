from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from fullcr.config import FullCRConfig
from fullcr.schema import Block, BlockType, FigureLabel, PageIR, PageMeta

_TAG_RE = re.compile(r"\\tag\{([^}]+)\}")
_TRAILING_EQNUM_RE = re.compile(r"\s*([（(]\s*\d+(?:[-.\u2013]\d+)*[a-zA-Z]?\s*[）)])\s*$")
_STANDALONE_EQNUM_RE = re.compile(r"^\s*([（(]\s*\d+(?:[-.\u2013]\d+)*[a-zA-Z]?\s*[）)])\s*$")
_CAPTION_PREFIX_RE = re.compile(
    r"^\s*(?:(?:附?[图表]|Fig\.?|Figure|Table)\s*(?:\d+|[（(][a-zA-Z0-9]+[）)])|(?:第\s*\d+\s*题|题\s*\d+)\s*(?:解|示|附)?[图表])",
    re.IGNORECASE,
)
_PAGE_NUM_RE = re.compile(r"^[-\u2014\s]*(\d+|[ivxlcdmIVXLCDM]+)[-\u2014\s]*$")
_ASCII_WORD_END_RE = re.compile(r"[A-Za-z0-9.,;:!?)}\]]$")
_ASCII_WORD_START_RE = re.compile(r"^[A-Za-z0-9(\[{]")


class ParserBackend(ABC):
    """Pluggable document parsing backend producing a normalized PageIR."""

    @abstractmethod
    def parse_page(self, clean_page_path: Path, workdir: Path, page_idx: int = 0) -> PageIR:
        raise NotImplementedError

    def parse_pages(self, items: list[tuple[Path, Path, int]]) -> list[PageIR]:
        """Parse multiple pages; subclasses may override to batch model loading in one isolated worker."""
        return [self.parse_page(clean_path, workdir, page_idx=page_idx) for clean_path, workdir, page_idx in items]


def _norm_bbox(bbox: list[float] | tuple[float, ...], width: float, height: float) -> tuple[float, float, float, float]:
    x0 = max(0.0, min(0.999, float(bbox[0]) / max(width, 1.0)))
    y0 = max(0.0, min(0.999, float(bbox[1]) / max(height, 1.0)))
    x1 = max(x0 + 1e-4, min(1.0, float(bbox[2]) / max(width, 1.0)))
    y1 = max(y0 + 1e-4, min(1.0, float(bbox[3]) / max(height, 1.0)))
    return (round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5))


def _overlap_ratio_a_in_b(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    return inter / area_a


def _to_relative_bbox(
    child: tuple[float, float, float, float],
    parent: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    pw = max(parent[2] - parent[0], 1e-6)
    ph = max(parent[3] - parent[1], 1e-6)
    rx0 = max(0.0, min(0.999, (child[0] - parent[0]) / pw))
    ry0 = max(0.0, min(0.999, (child[1] - parent[1]) / ph))
    rx1 = max(rx0 + 1e-4, min(1.0, (child[2] - parent[0]) / pw))
    ry1 = max(ry0 + 1e-4, min(1.0, (child[3] - parent[1]) / ph))
    return (round(rx0, 5), round(ry0, 5), round(rx1, 5), round(ry1, 5))


def _extract_lines_text(lines: list[dict[str, Any]], preserve_newlines: bool = False) -> str:
    line_parts: list[str] = []
    for line in lines:
        span_parts: list[str] = []
        for span in line.get("spans", []):
            stype = span.get("type", "text")
            content = str(span.get("content", ""))
            if stype == "inline_equation":
                c = content.strip()
                if c and not (c.startswith("$") and c.endswith("$")):
                    c = f"${c}$"
                span_parts.append(c)
            elif stype == "interline_equation":
                span_parts.append(content.strip())
            else:
                span_parts.append(content)
        raw_line = "".join(span_parts)
        if preserve_newlines:
            if raw_line.strip():
                line_parts.append(raw_line.rstrip())
        else:
            joined = raw_line.strip()
            if joined:
                line_parts.append(joined)

    if preserve_newlines:
        return "\n".join(line_parts)

    if not line_parts:
        return ""
    merged = line_parts[0]
    for nxt in line_parts[1:]:
        if _ASCII_WORD_END_RE.search(merged) and _ASCII_WORD_START_RE.search(nxt):
            merged += " " + nxt
        else:
            merged += nxt
    return merged


def _extract_nested_block_text(rb: dict[str, Any], preserve_newlines: bool = False) -> str:
    if rb.get("lines"):
        return _extract_lines_text(rb["lines"], preserve_newlines=preserve_newlines)
    sub_texts: list[str] = []
    for sub in rb.get("blocks", []):
        t = _extract_nested_block_text(sub, preserve_newlines=preserve_newlines)
        if t:
            sub_texts.append(t)
    return "\n".join(sub_texts) if preserve_newlines else " ".join(sub_texts)


def _extract_equation_and_tag(raw_latex: str) -> tuple[str, str | None]:
    text = raw_latex.strip()
    eq_num: str | None = None
    m = _TAG_RE.search(text)
    if m:
        raw_tag = m.group(1).strip()
        eq_num = raw_tag if raw_tag.startswith("(") else f"({raw_tag})"
        text = _TAG_RE.sub("", text).strip()
    else:
        m2 = _TRAILING_EQNUM_RE.search(text)
        if m2:
            raw_tag = m2.group(1).strip().replace("（", "(").replace("）", ")")
            eq_num = raw_tag
            text = text[: m2.start()].strip()
    if text.startswith("$$") and text.endswith("$$"):
        text = text[2:-2].strip()
    return text, eq_num


def _extract_table_html(raw_block: dict[str, Any]) -> str:
    for sub in raw_block.get("blocks", []):
        if sub.get("type") == "table_body":
            for line in sub.get("lines", []):
                for span in line.get("spans", []):
                    if span.get("html"):
                        return str(span["html"])
    for line in raw_block.get("lines", []):
        for span in line.get("spans", []):
            if span.get("html"):
                return str(span["html"])
    return ""


def _clamp_norm_bbox(
    bbox: list[float] | tuple[float, ...] | None,
    width: float,
    height: float,
) -> tuple[float, float, float, float]:
    if not bbox or len(bbox) != 4:
        return (0.0, 0.0, 1.0, 1.0)
    vals = [float(v) for v in bbox]
    # MinerU 4.x docvortex.middle already uses normalized [0, 1] coordinates
    if max(vals) <= 1.001 and min(vals) >= -0.001:
        x0 = max(0.0, min(0.999, vals[0]))
        y0 = max(0.0, min(0.999, vals[1]))
        x1 = max(x0 + 1e-4, min(1.0, vals[2]))
        y1 = max(y0 + 1e-4, min(1.0, vals[3]))
        return (round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5))
    return _norm_bbox(vals, width, height)


def _extract_v4_inline_spans(spans: Any, collapse_newlines: bool = False) -> str:
    if isinstance(spans, str):
        text = spans
    elif isinstance(spans, list):
        parts: list[str] = []
        for sp in spans:
            if not isinstance(sp, dict):
                continue
            stype = sp.get("type", "text")
            content = sp.get("content", "")
            if stype == "equation_inline":
                c = str(content).strip()
                if c and not (c.startswith("$") and c.endswith("$")):
                    c = f"${c}$"
                parts.append(c)
            elif stype == "hyperlink" and isinstance(content, list):
                parts.append(_extract_v4_inline_spans(content, collapse_newlines=collapse_newlines))
            else:
                parts.append(str(content))
        text = "".join(parts)
    else:
        text = ""
    if collapse_newlines:
        text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip()


def _extract_v4_list_text(children: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for ch in children:
        ctype = ch.get("type", "")
        if ctype in {"list", "index"} and isinstance(ch.get("content"), list):
            sub = _extract_v4_list_text(ch["content"])
            if sub:
                lines.append(sub)
        else:
            t = _extract_v4_inline_spans(ch.get("content", []), collapse_newlines=True)
            if t:
                lines.append(t)
    return "\n".join(lines)


def _title_align(bbox: tuple[float, float, float, float]) -> str:
    """Detect visually centered document/exam titles vs left-flush section headings."""
    cx = 0.5 * (bbox[0] + bbox[2])
    bw = bbox[2] - bbox[0]
    if abs(cx - 0.50) <= 0.08 and bw <= 0.78:
        return "center"
    return "left"


def _postprocess_body_blocks(
    body_blocks: list[Block],
    header_blocks: list[Block],
    footer_blocks: list[Block],
    w: int,
    h: int,
    page_idx: int,
) -> PageIR:
    # Pass 2.5: Merge standalone right-edge sibling equation-number blocks (e.g. "(17-44)") onto display_math
    merged_tag_ids: set[str] = set()
    eq_blocks = [b for b in body_blocks if b.type == "display_math" and not b.equation_number]
    for blk in body_blocks:
        if blk.type != "paragraph":
            continue
        m = _STANDALONE_EQNUM_RE.match(blk.content)
        if not m:
            continue
        cy_tag = 0.5 * (blk.bbox_norm[1] + blk.bbox_norm[3])
        best_eq = None
        best_dy = 0.04
        for eq in eq_blocks:
            cy_eq = 0.5 * (eq.bbox_norm[1] + eq.bbox_norm[3])
            dy = abs(cy_tag - cy_eq)
            if dy <= best_dy and blk.bbox_norm[0] >= eq.bbox_norm[2] - 0.05:
                best_dy = dy
                best_eq = eq
        if best_eq is not None:
            best_eq.equation_number = m.group(1).strip().replace("（", "(").replace("）", ")")
            # Expand equation right edge so horizontal band solver tracks exact column extent
            best_eq.bbox_norm = (
                best_eq.bbox_norm[0],
                min(best_eq.bbox_norm[1], blk.bbox_norm[1]),
                max(best_eq.bbox_norm[2], blk.bbox_norm[2]),
                max(best_eq.bbox_norm[3], blk.bbox_norm[3]),
            )
            merged_tag_ids.add(blk.id)
    if merged_tag_ids:
        body_blocks = [b for b in body_blocks if b.id not in merged_tag_ids]

    # Pass 2.6: Bind standalone caption paragraphs ("图 17-9 ...", "Fig. ...") directly adjacent to uncaptioned figures/tables
    uncaptioned_figs = [b for b in body_blocks if b.type in {"figure", "table"} and not b.caption_block_id]
    for fig in uncaptioned_figs:
        fx0, fy0, fx1, fy1 = fig.bbox_norm
        fw = max(fx1 - fx0, 1e-4)
        best_cap: Block | None = None
        best_gap = 0.065
        for blk in body_blocks:
            if blk.type != "paragraph":
                continue
            if not _CAPTION_PREFIX_RE.match(blk.content):
                continue
            bx0, by0, bx1, by1 = blk.bbox_norm
            x_inter = min(fx1, bx1) - max(fx0, bx0)
            if x_inter / min(fw, max(bx1 - bx0, 1e-4)) < 0.45:
                continue
            # Figure captions sit directly below; table captions may sit above or below
            gap_below = by0 - fy1
            gap_above = fy0 - by1
            if -0.01 <= gap_below <= best_gap:
                best_gap = gap_below
                best_cap = blk
            elif fig.type == "table" and -0.01 <= gap_above <= best_gap:
                best_gap = gap_above
                best_cap = blk
        if best_cap is not None:
            best_cap.type = "figure_caption"
            best_cap.align = "center"
            best_cap.content = re.sub(r"\s*\n\s*", " ", best_cap.content).strip()
            fig.caption_block_id = best_cap.id

    # Pass 2.7: Drop tiny uncaptioned page-edge border artifacts (desk slivers, sticky tabs, thumb corners)
    cleaned_body: list[Block] = []
    for blk in body_blocks:
        if blk.type == "figure" and not blk.caption_block_id and not blk.in_figure_spans:
            bx0, by0, bx1, by1 = blk.bbox_norm
            bw, bh = bx1 - bx0, by1 - by0
            touches_edge = bx0 <= 0.025 or bx1 >= 0.975 or by0 <= 0.025 or by1 >= 0.975
            if touches_edge and (bw < 0.09 or bh < 0.06 or (bw * bh) < 0.008):
                continue
        cleaned_body.append(blk)
    body_blocks = cleaned_body

    blocks = header_blocks + body_blocks + footer_blocks

    # Pass 4: Flag isolated narrow margin handwriting candidates outside main body bounds.
    wide_body = [
        b
        for b in body_blocks
        if b.type in {"paragraph", "display_math", "table", "title"} and (b.bbox_norm[2] - b.bbox_norm[0]) >= 0.35
    ]
    if wide_body:
        body_x0 = float(np.median([b.bbox_norm[0] for b in wide_body]))
        body_x1 = float(np.median([b.bbox_norm[2] for b in wide_body]))
        for b in body_blocks:
            if b.type != "paragraph" or b.is_margin_candidate:
                continue
            bw = b.bbox_norm[2] - b.bbox_norm[0]
            if bw <= 0.22 and (b.bbox_norm[2] <= body_x0 + 0.01 or b.bbox_norm[0] >= body_x1 - 0.01):
                b.is_margin_candidate = True

    for idx, b in enumerate(blocks):
        b.reading_order = idx

    return PageIR(
        page_idx=page_idx,
        page_meta=PageMeta(width_px=w, height_px=h, aspect_ratio=round(w / max(h, 1), 5)),
        blocks=blocks,
    )


def _mineru_v4_to_page_ir(
    middle_json: dict[str, Any],
    page_size: tuple[int, int] | None = None,
    page_idx: int = 0,
) -> PageIR:
    """Convert MinerU 4.x docvortex.middle v2.0 JSON into a normalized FullCR PageIR."""
    pages = middle_json.get("pages", [])
    w, h = page_size or (1000, 1400)
    if not pages:
        return PageIR(
            page_idx=page_idx,
            page_meta=PageMeta(width_px=w, height_px=h, aspect_ratio=round(w / max(h, 1), 5)),
            blocks=[],
        )

    page_data = pages[min(page_idx, len(pages) - 1)]
    raw_blocks: list[dict[str, Any]] = list(page_data.get("blocks", []))

    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"b_{counter:03d}"

    # Pass 1: Pre-collect visual figure blocks (image / chart) so stray inside text/math can be captured
    fig_by_raw_idx: dict[int, tuple[Block, Block | None]] = {}
    fig_blocks: list[Block] = []
    for ridx, rb in enumerate(raw_blocks):
        btype = str(rb.get("type", ""))
        if btype in {"image", "chart"}:
            children = rb.get("content", []) if isinstance(rb.get("content"), list) else []
            body_sub = next((c for c in children if c.get("type") in {"image_body", "chart_body"}), None)
            cap_sub = next((c for c in children if c.get("type") in {"image_caption", "chart_caption"}), None)
            fig_bbox = _clamp_norm_bbox((body_sub or rb).get("bbox"), w, h)
            cap_id: str | None = None
            cap_block: Block | None = None
            if cap_sub is not None:
                cap_text = _extract_v4_inline_spans(cap_sub.get("content", []), collapse_newlines=True)
                if cap_text:
                    cap_id = next_id()
                    cap_block = Block(
                        id=cap_id,
                        type="figure_caption",
                        bbox_norm=_clamp_norm_bbox(cap_sub.get("bbox"), w, h),
                        reading_order=0,
                        content=cap_text,
                        align="center",
                    )
            fig_block = Block(
                id=next_id(),
                type="figure",
                bbox_norm=fig_bbox,
                reading_order=0,
                caption_block_id=cap_id,
            )
            fig_by_raw_idx[ridx] = (fig_block, cap_block)
            fig_blocks.append(fig_block)

    def _capture_into_figure(bbox: tuple[float, float, float, float], text: str) -> bool:
        for fb in fig_blocks:
            if _overlap_ratio_a_in_b(bbox, fb.bbox_norm) >= 0.70:
                fb.in_figure_spans.append(
                    FigureLabel(text=text, bbox_rel=_to_relative_bbox(bbox, fb.bbox_norm))
                )
                return True
        return False

    header_blocks: list[Block] = []
    body_blocks: list[Block] = []
    footer_blocks: list[Block] = []

    for ridx, rb in enumerate(raw_blocks):
        if ridx in fig_by_raw_idx:
            fb, cb = fig_by_raw_idx[ridx]
            body_blocks.append(fb)
            if cb is not None:
                body_blocks.append(cb)
            continue

        btype = str(rb.get("type", "text"))
        bbox = _clamp_norm_bbox(rb.get("bbox"), w, h)
        y_center = 0.5 * (bbox[1] + bbox[3])

        if btype == "header":
            txt = _extract_v4_inline_spans(rb.get("content", []), collapse_newlines=True)
            if txt:
                header_blocks.append(
                    Block(
                        id=next_id(),
                        type="header",
                        bbox_norm=bbox,
                        reading_order=0,
                        content=txt,
                        font_size_rel=0.85,
                        align="right" if bbox[0] > 0.4 else "left",
                    )
                )
        elif btype == "footer":
            txt = _extract_v4_inline_spans(rb.get("content", []), collapse_newlines=True)
            if txt:
                footer_blocks.append(
                    Block(
                        id=next_id(),
                        type="footer",
                        bbox_norm=bbox,
                        reading_order=0,
                        content=txt,
                        font_size_rel=0.85,
                        align="center",
                    )
                )
        elif btype == "page_number":
            txt = _extract_v4_inline_spans(rb.get("content", []), collapse_newlines=True)
            if txt:
                align = "right" if bbox[0] > 0.6 else ("left" if bbox[2] < 0.4 else "center")
                target = footer_blocks if y_center >= 0.5 else header_blocks
                target.append(
                    Block(
                        id=next_id(),
                        type="page_number",
                        bbox_norm=bbox,
                        reading_order=0,
                        content=txt,
                        font_size_rel=0.85,
                        align=align,  # type: ignore[arg-type]
                    )
                )
        elif btype == "aside_text":
            txt = _extract_v4_inline_spans(rb.get("content", []), collapse_newlines=True)
            if txt:
                body_blocks.append(
                    Block(
                        id=next_id(),
                        type="paragraph",
                        bbox_norm=bbox,
                        reading_order=0,
                        content=txt,
                        is_margin_candidate=True,
                    )
                )
        elif btype in {"doc_title", "paragraph_title"}:
            txt = _extract_v4_inline_spans(rb.get("content", []), collapse_newlines=True)
            if txt and not _capture_into_figure(bbox, txt):
                body_blocks.append(
                    Block(
                        id=next_id(),
                        type="title",
                        bbox_norm=bbox,
                        reading_order=0,
                        content=txt,
                        font_size_rel=1.25 if btype == "doc_title" else 1.12,
                        align=_title_align(bbox),  # type: ignore[arg-type]
                    )
                )
        elif btype in {"text", "ref_text", "page_footnote"}:
            txt = _extract_v4_inline_spans(rb.get("content", []), collapse_newlines=True)
            if txt and not _capture_into_figure(bbox, txt):
                body_blocks.append(
                    Block(
                        id=next_id(),
                        type="paragraph",
                        bbox_norm=bbox,
                        reading_order=0,
                        content=txt,
                    )
                )
        elif btype == "equation":
            raw_eq = str(rb.get("content", "")).strip()
            if raw_eq and not _capture_into_figure(bbox, raw_eq):
                latex, eq_num = _extract_equation_and_tag(raw_eq)
                body_blocks.append(
                    Block(
                        id=next_id(),
                        type="display_math",
                        bbox_norm=bbox,
                        reading_order=0,
                        content=raw_eq,
                        latex=latex,
                        equation_number=eq_num,
                        align="center",
                    )
                )
        elif btype == "table":
            children = rb.get("content", []) if isinstance(rb.get("content"), list) else []
            body_sub = next((c for c in children if c.get("type") == "table_body"), None)
            cap_sub = next((c for c in children if c.get("type") == "table_caption"), None)
            html_str = str(body_sub.get("content", "")) if isinstance(body_sub, dict) else ""
            cap_id = None
            if cap_sub is not None:
                cap_txt = _extract_v4_inline_spans(cap_sub.get("content", []), collapse_newlines=True)
                if cap_txt:
                    cap_id = next_id()
                    body_blocks.append(
                        Block(
                            id=cap_id,
                            type="figure_caption",
                            bbox_norm=_clamp_norm_bbox(cap_sub.get("bbox"), w, h),
                            reading_order=0,
                            content=cap_txt,
                            align="center",
                        )
                    )
            body_blocks.append(
                Block(
                    id=next_id(),
                    type="table",
                    bbox_norm=bbox,
                    reading_order=0,
                    html_table=html_str,
                    caption_block_id=cap_id,
                )
            )
        elif btype == "code":
            children = rb.get("content", []) if isinstance(rb.get("content"), list) else []
            body_sub = next((c for c in children if c.get("type") in {"code_body", "algorithm_body"}), None)
            if body_sub is not None:
                if body_sub.get("type") == "algorithm_body":
                    code_txt = _extract_v4_inline_spans(body_sub.get("content", []), collapse_newlines=False)
                else:
                    code_txt = str(body_sub.get("content", "")).strip("\n")
                if code_txt.strip():
                    body_blocks.append(
                        Block(
                            id=next_id(),
                            type="pseudocode",
                            bbox_norm=bbox,
                            reading_order=0,
                            content=code_txt,
                        )
                    )
        elif btype in {"list", "index"}:
            children = rb.get("content", []) if isinstance(rb.get("content"), list) else []
            txt = _extract_v4_list_text(children)
            if txt:
                body_blocks.append(
                    Block(
                        id=next_id(),
                        type="paragraph",
                        bbox_norm=bbox,
                        reading_order=0,
                        content=txt,
                    )
                )

    return _postprocess_body_blocks(body_blocks, header_blocks, footer_blocks, w, h, page_idx)


def mineru_middle_json_to_page_ir(
    middle_json: dict[str, Any],
    page_size: tuple[int, int] | None = None,
    page_idx: int = 0,
) -> PageIR:
    """Convert MinerU middle.json (both v4 docvortex.middle and legacy v2/v3 pdf_info) into FullCR PageIR."""
    if "pages" in middle_json and "pdf_info" not in middle_json:
        return _mineru_v4_to_page_ir(middle_json, page_size=page_size, page_idx=page_idx)

    pdf_info = middle_json.get("pdf_info", [])
    if not pdf_info:
        w, h = page_size or (1000, 1400)
        return PageIR(
            page_idx=page_idx,
            page_meta=PageMeta(width_px=w, height_px=h, aspect_ratio=w / h),
            blocks=[],
        )

    page_data = pdf_info[min(page_idx, len(pdf_info) - 1)]
    ps = page_data.get("page_size")
    if ps and len(ps) == 2:
        w, h = int(ps[0]), int(ps[1])
    elif page_size:
        w, h = page_size
    else:
        w, h = (1000, 1400)

    raw_para_blocks: list[dict[str, Any]] = list(page_data.get("para_blocks", []))
    raw_discarded: list[dict[str, Any]] = list(page_data.get("discarded_blocks", []))

    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"b_{counter:03d}"

    # Pass 1: Pre-collect figure bboxes (with original index) so both text and math inside figures can be captured.
    fig_by_raw_idx: dict[int, tuple[Block, Block | None]] = {}
    fig_blocks: list[Block] = []
    for ridx, rb in enumerate(raw_para_blocks):
        if rb.get("type") == "image":
            sub_blocks = rb.get("blocks", [])
            body_sub = next((s for s in sub_blocks if s.get("type") == "image_body"), None)
            cap_sub = next((s for s in sub_blocks if s.get("type") == "image_caption"), None)
            fig_bbox = _norm_bbox((body_sub or rb)["bbox"], w, h)
            cap_id: str | None = None
            cap_block: Block | None = None
            if cap_sub is not None:
                cap_text = _extract_lines_text(cap_sub.get("lines", []))
                if cap_text:
                    cap_id = next_id()
                    cap_block = Block(
                        id=cap_id,
                        type="figure_caption",
                        bbox_norm=_norm_bbox(cap_sub["bbox"], w, h),
                        reading_order=0,
                        content=cap_text,
                        align="center",
                    )
            fig_block = Block(
                id=next_id(),
                type="figure",
                bbox_norm=fig_bbox,
                reading_order=0,
                caption_block_id=cap_id,
            )
            fig_by_raw_idx[ridx] = (fig_block, cap_block)
            fig_blocks.append(fig_block)

    def _capture_into_figure(bbox: tuple[float, float, float, float], text: str) -> bool:
        for fb in fig_blocks:
            if _overlap_ratio_a_in_b(bbox, fb.bbox_norm) >= 0.70:
                fb.in_figure_spans.append(
                    FigureLabel(text=text, bbox_rel=_to_relative_bbox(bbox, fb.bbox_norm))
                )
                return True
        return False

    # Pass 2: Extract body blocks while preserving MinerU's column-aware reading order.
    body_blocks: list[Block] = []
    for ridx, rb in enumerate(raw_para_blocks):
        if ridx in fig_by_raw_idx:
            fb, cb = fig_by_raw_idx[ridx]
            body_blocks.append(fb)
            if cb is not None:
                body_blocks.append(cb)
            continue

        btype = rb.get("type", "text")
        bbox = _norm_bbox(rb["bbox"], w, h)

        if btype in {"text", "title", "list"}:
            text = _extract_nested_block_text(rb, preserve_newlines=(btype == "list"))
            if not text:
                continue
            if _capture_into_figure(bbox, text):
                continue

            mapped_type: BlockType = "title" if btype == "title" else "paragraph"
            body_blocks.append(
                Block(
                    id=next_id(),
                    type=mapped_type,
                    bbox_norm=bbox,
                    reading_order=0,
                    content=text,
                    font_size_rel=1.25 if mapped_type == "title" else 1.0,
                    align=_title_align(bbox) if mapped_type == "title" else "left",  # type: ignore[arg-type]
                )
            )
        elif btype == "interline_equation":
            raw_eq = _extract_lines_text(rb.get("lines", []))
            if not raw_eq:
                continue
            if _capture_into_figure(bbox, raw_eq):
                continue
            latex, eq_num = _extract_equation_and_tag(raw_eq)
            body_blocks.append(
                Block(
                    id=next_id(),
                    type="display_math",
                    bbox_norm=bbox,
                    reading_order=0,
                    content=raw_eq,
                    latex=latex,
                    equation_number=eq_num,
                    align="center",
                )
            )
        elif btype == "table":
            html_str = _extract_table_html(rb)
            cap_sub = next((s for s in rb.get("blocks", []) if s.get("type") == "table_caption"), None)
            cap_id = None
            if cap_sub is not None:
                cap_txt = _extract_lines_text(cap_sub.get("lines", []))
                if cap_txt:
                    cap_id = next_id()
                    body_blocks.append(
                        Block(
                            id=cap_id,
                            type="figure_caption",
                            bbox_norm=_norm_bbox(cap_sub["bbox"], w, h),
                            reading_order=0,
                            content=cap_txt,
                            align="center",
                        )
                    )
            body_blocks.append(
                Block(
                    id=next_id(),
                    type="table",
                    bbox_norm=bbox,
                    reading_order=0,
                    html_table=html_str,
                    caption_block_id=cap_id,
                )
            )
        elif btype in {"code", "algorithm", "pseudocode"}:
            text = _extract_nested_block_text(rb, preserve_newlines=True)
            if text:
                body_blocks.append(
                    Block(
                        id=next_id(),
                        type="pseudocode",
                        bbox_norm=bbox,
                        reading_order=0,
                        content=text,
                    )
                )

    # Pass 3: Preserve only top (<=15%) and bottom (>=85%) headers, footers, and page numbers from discarded_blocks.
    header_blocks: list[Block] = []
    footer_blocks: list[Block] = []
    for db in raw_discarded:
        text = _extract_lines_text(db.get("lines", [])).strip()
        if not text:
            continue
        bbox = _norm_bbox(db["bbox"], w, h)
        y_center = 0.5 * (bbox[1] + bbox[3])
        dtype = str(db.get("type", "")).lower()

        if y_center > 0.15 and y_center < 0.85 and dtype not in {"header", "footer", "page_number"}:
            # Skip mid-page stamps/watermarks/noise
            continue

        if _PAGE_NUM_RE.match(text) and (y_center >= 0.85 or y_center <= 0.15):
            mapped: BlockType = "page_number"
            align = "right" if bbox[0] > 0.6 else ("left" if bbox[2] < 0.4 else "center")
            target_list = footer_blocks if y_center >= 0.5 else header_blocks
        elif dtype == "header" or y_center <= 0.15:
            mapped = "header"
            align = "right" if bbox[0] > 0.4 else "left"
            target_list = header_blocks
        else:
            mapped = "footer"
            align = "center"
            target_list = footer_blocks

        target_list.append(
            Block(
                id=next_id(),
                type=mapped,
                bbox_norm=bbox,
                reading_order=0,
                content=text,
                font_size_rel=0.85,
                align=align,  # type: ignore[arg-type]
            )
        )

    return _postprocess_body_blocks(body_blocks, header_blocks, footer_blocks, w, h, page_idx)


class MinerUBackend(ParserBackend):
    """Runs MinerU in an isolated subprocess so RTX 5060 VRAM is fully reclaimed upon exit."""

    def __init__(self, config: FullCRConfig) -> None:
        self.config = config

    def _build_env(self) -> dict[str, str]:
        mineru_home = (self.config.model_cache_dir / "mineru").resolve()
        mineru_home.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["MINERU_HOME"] = str(mineru_home)
        env.setdefault("HF_HOME", str(self.config.model_cache_dir))
        env.setdefault("MODELSCOPE_CACHE", str(self.config.model_cache_dir / "modelscope"))
        env.setdefault("MINERU_DEVICE_MODE", self.config.device)
        if self.config.offline:
            env["MINERU_MODEL_SOURCE"] = "local"
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
        else:
            env.setdefault("MINERU_MODEL_SOURCE", "auto")
        return env

    def _invoke_worker(self, cmd: list[str], num_pages: int) -> None:
        timeout_sec = max(300, 120 * max(1, num_pages))
        try:
            proc = subprocess.run(
                cmd,
                env=self._build_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"MinerU subprocess timed out after {timeout_sec}s") from exc
        if proc.returncode != 0:
            err_tail = (proc.stderr or "")[-1200:] or (proc.stdout or "")[-1200:]
            raise RuntimeError(f"MinerU subprocess failed (exit {proc.returncode}): {err_tail}")

    def parse_page(self, clean_page_path: Path, workdir: Path, page_idx: int = 0) -> PageIR:
        mineru_out = (workdir / "mineru_raw").resolve()
        mineru_out.mkdir(parents=True, exist_ok=True)
        out_json = mineru_out / f"{clean_page_path.stem}_middle.json"
        cmd = [
            sys.executable,
            "-m",
            "fullcr.stages._mineru_worker",
            "--input",
            str(clean_page_path.resolve()),
            "--output-json",
            str(out_json),
            "--backend",
            self.config.mineru_backend,
        ]
        self._invoke_worker(cmd, num_pages=1)
        if not out_json.exists():
            raise FileNotFoundError(f"MinerU worker completed but {out_json} was not created")

        middle_data = json.loads(out_json.read_text(encoding="utf-8"))
        with Image.open(clean_page_path) as im:
            page_size = im.size
        return mineru_middle_json_to_page_ir(middle_data, page_size=page_size, page_idx=page_idx)

    def parse_pages(self, items: list[tuple[Path, Path, int]]) -> list[PageIR]:
        if not items:
            return []
        if len(items) == 1:
            clean_path, workdir, page_idx = items[0]
            return [self.parse_page(clean_path, workdir, page_idx=page_idx)]

        manifest_entries: list[dict[str, str]] = []
        outputs: list[tuple[Path, Path, int]] = []
        for clean_path, workdir, page_idx in items:
            mineru_out = (workdir / "mineru_raw").resolve()
            mineru_out.mkdir(parents=True, exist_ok=True)
            out_json = mineru_out / f"{clean_path.stem}_middle.json"
            manifest_entries.append({"input": str(clean_path.resolve()), "output_json": str(out_json)})
            outputs.append((clean_path, out_json, page_idx))

        manifest_dir = (items[0][1] / "mineru_raw").resolve()
        manifest_path = manifest_dir / "_batch_manifest.json"
        manifest_path.write_text(json.dumps(manifest_entries, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [
            sys.executable,
            "-m",
            "fullcr.stages._mineru_worker",
            "--manifest",
            str(manifest_path),
            "--backend",
            self.config.mineru_backend,
        ]
        self._invoke_worker(cmd, num_pages=len(items))

        results: list[PageIR] = []
        for clean_path, out_json, page_idx in outputs:
            if not out_json.exists():
                raise FileNotFoundError(f"MinerU worker completed but {out_json} was not created")
            middle_data = json.loads(out_json.read_text(encoding="utf-8"))
            with Image.open(clean_path) as im:
                page_size = im.size
            results.append(mineru_middle_json_to_page_ir(middle_data, page_size=page_size, page_idx=page_idx))
        return results


def run_stage2(
    clean_page_path: Path,
    workdir: Path,
    config: FullCRConfig,
    backend: ParserBackend | None = None,
    page_idx: int = 0,
) -> PageIR:
    """Execute Stage 2 full-element parsing and persist page_ir.json."""
    workdir.mkdir(parents=True, exist_ok=True)
    active_backend = backend or MinerUBackend(config)
    page_ir = active_backend.parse_page(clean_page_path, workdir, page_idx=page_idx)
    (workdir / "page_ir.json").write_text(
        page_ir.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return page_ir


def run_stage2_batch(
    items: list[tuple[Path, Path, int]],
    config: FullCRConfig,
    backend: ParserBackend | None = None,
) -> list[PageIR]:
    """Execute Stage 2 across multiple pages in a single batched backend invocation and persist page_ir.json."""
    if not items:
        return []
    for _, workdir, _ in items:
        workdir.mkdir(parents=True, exist_ok=True)
    active_backend = backend or MinerUBackend(config)
    page_irs = active_backend.parse_pages(items)
    for (_, workdir, _), page_ir in zip(items, page_irs, strict=True):
        (workdir / "page_ir.json").write_text(
            page_ir.model_dump_json(indent=2),
            encoding="utf-8",
        )
    return page_irs
