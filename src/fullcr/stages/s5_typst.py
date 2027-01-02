from __future__ import annotations

import json
import re
import shutil
import subprocess
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pymupdf
import tex2typst

from fullcr.config import FullCRConfig
from fullcr.schema import AnchorCoord, Block, FigureAsset, PageIR

_INLINE_MATH_RE = re.compile(r"\$([^$\n]+?)\$")
_TYPST_ESCAPE_RE = re.compile(r"([#*_<>@\\\[\]`$])")
_LENGTH_PT_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s*(pt|mm|cm|in)$")
_SPACED_DIGITS_RE = re.compile(r"(?<=\d)\s+(?=\d)")
_SPACED_DECIMAL_RE = re.compile(r"(?<=\d)\s*\.\s*(?=\d)")
_SPACED_CJK_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
_ROMAN_MACRO_RE = re.compile(r"(\\(?:mathrm|text|mathbf|operatorname))\{([^{}]+)\}")
_SPACED_SINGLE_LETTERS_RE = re.compile(r"^[A-Za-z](?:\s+[A-Za-z]){1,7}$")
_CETZ_IMPORT_LINE_RE = re.compile(r"^\s*#import\s+.+$")


@lru_cache(maxsize=4)
def _query_available_typst_fonts(typst_bin: str = "typst") -> tuple[str, ...]:
    try:
        proc = subprocess.run(
            [typst_bin, "fonts"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            return tuple(line.strip() for line in (proc.stdout or "").splitlines() if line.strip())
    except (OSError, subprocess.SubprocessError):
        return ()
    return ()


def select_cjk_fonts(typst_bin: str = "typst") -> dict[str, str]:
    """Select installed CJK textbook fonts via `typst fonts` with safe Windows fallbacks."""
    available = set(_query_available_typst_fonts(typst_bin))

    def pick(candidates: list[str], default: str) -> str:
        for name in candidates:
            if name in available:
                return name
        return default

    return {
        "serif": pick(["SimSun", "STSong", "Noto Serif SC", "NSimSun", "Microsoft YaHei"], "SimSun"),
        "sans": pick(["SimHei", "Noto Sans SC", "Microsoft YaHei", "Arial"], "SimHei"),
        "caption": pick(["KaiTi", "STKaiti", "FangSong", "SimSun", "Noto Serif SC"], "KaiTi"),
        "mono": pick(["Consolas", "DejaVu Sans Mono", "Courier New"], "Consolas"),
    }


def _escape_typst_prose(text: str) -> str:
    return _TYPST_ESCAPE_RE.sub(r"\\\1", text)


def _balanced_delims(s: str) -> bool:
    depth = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def _safe_math_literal(raw: str) -> str:
    escaped = raw.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _extract_balanced_macro_arg(text: str, macro_prefix: str) -> tuple[str, str, str] | None:
    """Find first occurrence of macro_prefix{...} with balanced braces, returning (before, inner, after)."""
    idx = text.find(macro_prefix + "{")
    if idx == -1:
        return None
    brace_start = idx + len(macro_prefix)
    depth = 0
    i = brace_start
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[:idx], text[brace_start + 1 : i], text[i + 1 :]
        i += 1
    return None


def _normalize_latex_tokens(cleaned: str) -> str:
    """Normalize MinerU 4.x spaced digits/decimals/units/CJK tokens before LaTeX->Typst conversion."""
    # Collapse spaces between adjacent digits (e.g. "5 5 2" -> "552", "1 0" -> "10") and decimals ("1 . 3 8" -> "1.38")
    cleaned = _SPACED_DIGITS_RE.sub("", cleaned)
    cleaned = _SPACED_DECIMAL_RE.sub(".", cleaned)
    cleaned = _SPACED_CJK_RE.sub("", cleaned)

    def _fix_roman_macro(match: re.Match[str]) -> str:
        macro, inner = match.group(1), match.group(2).strip().strip("~")
        inner = _SPACED_CJK_RE.sub("", inner)
        if _SPACED_SINGLE_LETTERS_RE.match(inner):
            inner = re.sub(r"\s+", "", inner)
        return f"{macro}{{{inner}}}"

    cleaned = _ROMAN_MACRO_RE.sub(_fix_roman_macro, cleaned)
    return cleaned


def latex_to_typst_math(latex: str) -> str:
    """Convert LaTeX math string to Typst math, preserving phasor dot(X) and upright(e), with safe compile fallback."""
    cleaned = latex.strip()
    if cleaned.startswith("$$") and cleaned.endswith("$$"):
        cleaned = cleaned[2:-2].strip()
    elif cleaned.startswith("$") and cleaned.endswith("$"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return ""

    if not _balanced_delims(cleaned):
        return _safe_math_literal(cleaned)

    # Normalize common Chinese textbook LaTeX variants and MinerU spaced tokens before conversion
    cleaned = _normalize_latex_tokens(cleaned)
    cleaned = re.sub(r"\\text\{e\}", r"\\mathrm{e}", cleaned)
    cleaned = re.sub(r"\{\\rm\s+e\}", r"\\mathrm{e}", cleaned)
    cleaned = cleaned.replace(r"\,", " ").replace(r"\;", " ").replace(r"\!", "")

    # Convert \boxed{...} safely into Typst #rect(stroke: 0.5pt, inset: 3pt)[$...$]
    boxed_split = _extract_balanced_macro_arg(cleaned, r"\boxed")
    if boxed_split is not None:
        before, inner, after = boxed_split
        inner_typ = latex_to_typst_math(inner)
        parts = [
            latex_to_typst_math(before) if before.strip() else "",
            f"#rect(stroke: 0.5pt, inset: 3pt)[$ {inner_typ} $]",
            latex_to_typst_math(after) if after.strip() else "",
        ]
        return " ".join(p for p in parts if p).strip()

    try:
        typ = tex2typst.tex2typst(cleaned)
    except Exception:  # noqa: BLE001 - tex2typst raises untyped exceptions on malformed LaTeX
        return _safe_math_literal(cleaned)

    # Ensure standard Chinese EE upright Euler constant if tex2typst produced plain rm("e")
    typ = re.sub(r'\brm\("e"\)', "upright(e)", typ).strip()
    # Collapse spaced single-letter tokens inside upright(...) into quoted upright("...") so Typst
    # renders multi-letter units/subscripts like nm, BEQ without gaps and without unknown-variable errors.
    typ = re.sub(
        r"(?<![A-Za-z])upright\(([A-Za-z](?:\s+[A-Za-z]){1,7})\)",
        lambda m: f'upright("{"".join(m.group(1).split())}")',
        typ,
    )
    # Collapse spaces that tex2typst inserts between CJK characters and quote bare CJK runs in Typst math
    typ = _SPACED_CJK_RE.sub("", typ)
    if re.search(r"[\u4e00-\u9fff]", typ):
        quoted_parts = re.split(r'("[^"]*")', typ)
        typ = "".join(
            part if (idx % 2 == 1) else re.sub(r"[\u4e00-\u9fff]+", lambda m: f'"{m.group(0)}"', part)
            for idx, part in enumerate(quoted_parts)
        )
    # Guard against leftover raw LaTeX command backslashes that would fail Typst math compilation
    if re.search(r"\\[A-Za-z]+", typ):
        return _safe_math_literal(cleaned)
    return typ


def render_inline_text_to_typst(text: str) -> str:
    """Escape prose while translating inline $...$ LaTeX segments into Typst math."""
    out: list[str] = []
    last = 0
    for m in _INLINE_MATH_RE.finditer(text):
        if m.start() > last:
            out.append(_escape_typst_prose(text[last : m.start()]))
        math_typ = latex_to_typst_math(m.group(1))
        out.append(f"${math_typ}$" if math_typ else "")
        last = m.end()
    if last < len(text):
        out.append(_escape_typst_prose(text[last:]))
    return "".join(out)


class _SimpleHTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[dict[str, Any]]] = []
        self._cur_row: list[dict[str, Any]] | None = None
        self._cur_cell: dict[str, Any] | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "tr":
            self._cur_row = []
        elif t in {"td", "th"} and self._cur_row is not None:
            colspan = max(1, int(attr_map.get("colspan") or 1))
            rowspan = max(1, int(attr_map.get("rowspan") or 1))
            self._cur_cell = {"header": t == "th", "colspan": colspan, "rowspan": rowspan, "text": ""}
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._cur_cell is not None:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"td", "th"} and self._cur_cell is not None and self._cur_row is not None:
            self._cur_cell["text"] = "".join(self._buf).strip()
            self._cur_row.append(self._cur_cell)
            self._cur_cell = None
            self._buf = []
        elif t == "tr" and self._cur_row is not None:
            if self._cur_row:
                self.rows.append(self._cur_row)
            self._cur_row = None


def html_table_to_typst(html: str) -> str:
    """Convert HTML table (with colspan/rowspan and inline math) to Typst #table(...)."""
    parser = _SimpleHTMLTableParser()
    parser.feed(html)
    if not parser.rows:
        return ""

    # Determine true grid width accounting for active rowspans
    occupied: dict[tuple[int, int], bool] = {}
    max_cols = 1
    for r_idx, row in enumerate(parser.rows):
        c_idx = 0
        for cell in row:
            while occupied.get((r_idx, c_idx)):
                c_idx += 1
            cs = cell["colspan"]
            rs = cell["rowspan"]
            for dr in range(rs):
                for dc in range(cs):
                    occupied[(r_idx + dr, c_idx + dc)] = True
            c_idx += cs
            max_cols = max(max_cols, c_idx)

    cell_exprs: list[str] = []
    for row in parser.rows:
        for cell in row:
            body = render_inline_text_to_typst(cell["text"])
            if cell["header"]:
                body = f"*{body}*" if body else ""
            cs = cell["colspan"]
            rs = cell["rowspan"]
            if cs > 1 or rs > 1:
                args: list[str] = []
                if cs > 1:
                    args.append(f"colspan: {cs}")
                if rs > 1:
                    args.append(f"rowspan: {rs}")
                cell_exprs.append(f"  table.cell({', '.join(args)})[{body}],")
            else:
                cell_exprs.append(f"  [{body}],")

    cols_spec = f"({', '.join(['1fr'] * max_cols)})"
    return (
        "#align(center)[\n"
        f"  #table(\n"
        f"    columns: {cols_spec},\n"
        "    stroke: 0.5pt + black,\n"
        "    inset: 5pt,\n"
        "    align: center + horizon,\n"
        + "\n".join(cell_exprs)
        + "\n  )\n]"
    )


def compute_page_size_mm(aspect_ratio: float) -> tuple[float, float]:
    """Compute realistic physical page dimensions (mm), preserving landscape A3/A4 sheets."""
    ar = max(0.45, min(2.2, float(aspect_ratio)))
    if ar > 1.05:
        h_mm = 260.0
        w_mm = max(240.0, min(420.0, round(h_mm * ar, 1)))
        return (w_mm, h_mm)
    w_mm = 185.0
    h_mm = max(180.0, min(320.0, round(w_mm / ar, 1)))
    return (w_mm, h_mm)


def _union_bbox(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _expand_bound_captions(
    blocks: list[Block],
    bound_captions: dict[str, Block],
) -> list[Block]:
    out: list[Block] = []
    for b in blocks:
        out.append(b)
        if b.type in {"figure", "table"} and b.caption_block_id and b.caption_block_id in bound_captions:
            out.append(bound_captions[b.caption_block_id])
    return out


def _order_flow_cluster(
    cluster: list[Block],
    eff_bbox: dict[str, tuple[float, float, float, float]],
) -> list[Block]:
    """Order blocks in a flow cluster top-to-bottom, keeping same-baseline items left-to-right."""
    if len(cluster) <= 1:
        return list(cluster)
    by_y = sorted(cluster, key=lambda b: (eff_bbox[b.id][1], eff_bbox[b.id][0]))
    rows: list[list[Block]] = []
    for blk in by_y:
        _bx0, by0, _bx1, by1 = eff_bbox[blk.id]
        bh = max(by1 - by0, 1e-4)
        placed = False
        for row in rows:
            ry0 = min(eff_bbox[r.id][1] for r in row)
            ry1 = max(eff_bbox[r.id][3] for r in row)
            rh = max(ry1 - ry0, 1e-4)
            y_inter = min(by1, ry1) - max(by0, ry0)
            if y_inter >= 0.40 * min(bh, rh) or abs(by0 - ry0) <= 0.012:
                row.append(blk)
                placed = True
                break
        if not placed:
            rows.append([blk])
    ordered: list[Block] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda b: eff_bbox[b.id][0]))
    return ordered


def _split_cetz_imports(code: str) -> tuple[list[str], str]:
    """Hoist top-level #import lines out of L3 CeTZ snippets so Stage 5 never nests duplicate imports."""
    imports: list[str] = []
    body_lines: list[str] = []
    for line in code.splitlines():
        if _CETZ_IMPORT_LINE_RE.match(line):
            imp = line.strip()
            if imp not in imports:
                imports.append(imp)
        else:
            body_lines.append(line)
    return imports, "\n".join(body_lines).strip()


def solve_layout_bands(blocks: list[Block], *, allow_multi_column: bool = True) -> list[dict[str, Any]]:
    """Partition body blocks into horizontal flow, side-by-side grid, or multi-column bands."""
    body = [b for b in blocks if b.type not in {"header", "footer", "page_number"}]
    if not body:
        return []

    # Pair every figure/table's bound caption with its parent so captions never detach into another band/column
    block_by_id = {b.id: b for b in body}
    bound_captions: dict[str, Block] = {}
    eff_bbox: dict[str, tuple[float, float, float, float]] = {b.id: b.bbox_norm for b in body}
    for b in body:
        if b.type in {"figure", "table"} and b.caption_block_id and b.caption_block_id in block_by_id:
            cap = block_by_id[b.caption_block_id]
            bound_captions[cap.id] = cap
            eff_bbox[b.id] = _union_bbox(b.bbox_norm, cap.bbox_norm)

    primary = [b for b in body if b.id not in bound_captions]
    if not primary:
        return [{"kind": "flow", "blocks": list(body)}]

    # Check if the entire body is a balanced 2-column academic/exam page (minimal full-width blocks)
    if allow_multi_column:
        left_half = [b for b in primary if eff_bbox[b.id][2] <= 0.52]
        right_half = [b for b in primary if eff_bbox[b.id][0] >= 0.48]
        spanning = [b for b in primary if eff_bbox[b.id][0] < 0.45 and eff_bbox[b.id][2] > 0.55]
        if len(left_half) >= 4 and len(right_half) >= 4 and len(spanning) <= 2:
            left_sorted = _expand_bound_captions(sorted(left_half, key=lambda b: eff_bbox[b.id][1]), bound_captions)
            right_sorted = _expand_bound_captions(sorted(right_half, key=lambda b: eff_bbox[b.id][1]), bound_captions)
            min_col_y = min(eff_bbox[left_half[0].id][1], eff_bbox[right_half[0].id][1])
            top_span = _expand_bound_captions([b for b in spanning if eff_bbox[b.id][1] < min_col_y], bound_captions)
            bot_span = _expand_bound_captions([b for b in spanning if eff_bbox[b.id][1] >= min_col_y], bound_captions)
            out: list[dict[str, Any]] = []
            if top_span:
                out.append({"kind": "flow", "blocks": top_span})
            out.append(
                {
                    "kind": "multi_column",
                    "columns": 2,
                    "left": left_sorted,
                    "right": right_sorted,
                    "blocks": left_sorted + right_sorted,
                }
            )
            if bot_span:
                out.append({"kind": "flow", "blocks": bot_span})
            return out

    # Group into strict vertical overlap clusters (Y-interval projection; never swallow non-overlapping full-width lines)
    sorted_body = sorted(primary, key=lambda b: (eff_bbox[b.id][1], eff_bbox[b.id][0]))
    clusters: list[list[Block]] = []
    cur_cluster: list[Block] = [sorted_body[0]]
    cur_y1 = eff_bbox[sorted_body[0].id][3]

    for blk in sorted_body[1:]:
        if eff_bbox[blk.id][1] < cur_y1 - 0.002:
            cur_cluster.append(blk)
            cur_y1 = max(cur_y1, eff_bbox[blk.id][3])
        else:
            clusters.append(cur_cluster)
            cur_cluster = [blk]
            cur_y1 = eff_bbox[blk.id][3]
    clusters.append(cur_cluster)

    bands: list[dict[str, Any]] = []
    for cluster in clusters:
        if len(cluster) >= 2:
            # Find best horizontal split separating disjoint left/right subsets
            has_visual = any(b.type in {"figure", "table"} for b in cluster)
            xs = sorted({eff_bbox[b.id][2] for b in cluster})
            best_split: tuple[list[Block], list[Block], float] | None = None
            for split_x in xs[:-1]:
                left = [b for b in cluster if eff_bbox[b.id][2] <= split_x + 0.02]
                right = [b for b in cluster if eff_bbox[b.id][0] >= split_x - 0.02 and b not in left]
                if left and right and len(left) + len(right) == len(cluster):
                    left_h = max(eff_bbox[b.id][3] for b in left) - min(eff_bbox[b.id][1] for b in left)
                    right_h = max(eff_bbox[b.id][3] for b in right) - min(eff_bbox[b.id][1] for b in right)
                    # Only promote text-only overlaps to side_by_side if both sides form tall multi-line columns;
                    # short single-line "intro prose + equation" rows stay in natural reading-order flow.
                    if not has_visual and not (left_h >= 0.06 and right_h >= 0.06):
                        continue
                    lw = max(eff_bbox[b.id][2] for b in left) - min(eff_bbox[b.id][0] for b in left)
                    rw = max(eff_bbox[b.id][2] for b in right) - min(eff_bbox[b.id][0] for b in right)
                    ratio = max(0.28, min(0.72, lw / max(lw + rw, 1e-6)))
                    best_split = (
                        _expand_bound_captions(_order_flow_cluster(left, eff_bbox), bound_captions),
                        _expand_bound_captions(_order_flow_cluster(right, eff_bbox), bound_captions),
                        round(ratio, 3),
                    )
                    break
            if best_split is not None:
                left_b, right_b, l_ratio = best_split
                if (
                    has_visual
                    and bands
                    and bands[-1]["kind"] == "side_by_side"
                    and abs(bands[-1]["left_ratio"] - l_ratio) <= 0.18
                ):
                    bands[-1]["left"].extend(left_b)
                    bands[-1]["right"].extend(right_b)
                else:
                    bands.append(
                        {
                            "kind": "side_by_side",
                            "left": left_b,
                            "right": right_b,
                            "left_ratio": l_ratio,
                            "right_ratio": round(1.0 - l_ratio, 3),
                        }
                    )
                continue

        expanded = _expand_bound_captions(_order_flow_cluster(cluster, eff_bbox), bound_captions)
        if bands and bands[-1]["kind"] == "flow":
            bands[-1]["blocks"].extend(expanded)
        else:
            bands.append({"kind": "flow", "blocks": expanded})

    return bands


def _stage_asset_relative(asset_path: str, workdir: Path, block_id: str) -> str:
    src = Path(asset_path)
    assets_dir = workdir / "typst_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    dst = assets_dir / f"{block_id}{src.suffix}"
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return f"typst_assets/{dst.name}"


def _render_block_typst(
    block: Block,
    figures: dict[str, FigureAsset],
    fonts: dict[str, str],
    workdir: Path | None,
    container_norm_w: float = 0.86,
) -> str:
    anchor = f'#context [#metadata((id: "{block.id}", pos: here().position(), size: none)) <fullcr-anchor>];'

    if block.type == "title":
        txt = render_inline_text_to_typst(block.content)
        size_em = f"{max(1.08, min(1.32, block.font_size_rel)):.2f}em"
        title_body = f'#text(font: "{fonts["sans"]}", weight: "bold", size: {size_em})[{txt}]'
        if block.align in {"center", "right"}:
            title_body = f"#align({block.align})[{title_body}]"
        return f"#block(above: 0.85em, below: 0.45em, width: 100%)[{anchor}{title_body}]\n"

    if block.type == "paragraph":
        txt = render_inline_text_to_typst(block.content)
        return f"#par(first-line-indent: (amount: 2em, all: true))[{anchor}{txt}]\n"

    if block.type == "display_math":
        math_typ = latex_to_typst_math(block.latex or block.content)
        fit_eq = (
            "#layout(avail => {\n"
            f"      let eq = [$ {math_typ} $]\n"
            "      let sz = measure(eq)\n"
            "      if sz.width > avail.width and sz.width > 0pt {\n"
            "        let k = avail.width / sz.width * 100%\n"
            "        align(center)[#scale(x: k, y: k, reflow: true)[#eq]]\n"
            "      } else { align(center)[#eq] }\n"
            "    })"
        )
        if block.equation_number:
            eq_tag = _escape_typst_prose(block.equation_number)
            return (
                "#block(above: 0.42em, below: 0.42em, width: 100%)[\n"
                f"  {anchor}\n"
                "  #grid(\n"
                "    columns: (auto, 1fr, auto),\n"
                "    column-gutter: 4pt,\n"
                "    align: (left, center + horizon, right + horizon),\n"
                f"    [#hide[{eq_tag}]], [{fit_eq}], [{eq_tag}],\n"
                "  )\n"
                "]\n"
            )
        return f"#block(above: 0.42em, below: 0.42em, width: 100%)[{anchor}{fit_eq}]\n"

    if block.type == "table":
        tbl_typ = html_table_to_typst(block.html_table or "")
        return f"#block(above: 0.6em, below: 0.6em, width: 100%)[\n{anchor}\n{tbl_typ}\n]\n"

    if block.type == "figure_caption":
        txt = render_inline_text_to_typst(block.content)
        return (
            f'#block(above: 0.25em, below: 0.5em, width: 100%)[{anchor}#align(center)[#text(font: "{fonts["caption"]}", size: 0.88em)[{txt}]]]\n'
        )

    if block.type == "pseudocode":
        asset = figures.get(block.id)
        raw_code = (asset.code if asset and asset.code else block.content).replace("```", "")
        return (
            '#block(width: 100%, stroke: (top: 0.8pt + black, bottom: 0.8pt + black), inset: 6pt, above: 0.5em, below: 0.5em)[\n'
            f"  {anchor}\n"
            f'  #set text(font: "{fonts["mono"]}", size: 0.88em)\n'
            f"```\n{raw_code}\n```\n"
            "]\n"
        )

    if block.type == "figure":
        asset = figures.get(block.id)
        inner = "[Missing Figure]"
        fig_norm_w = max(0.05, block.bbox_norm[2] - block.bbox_norm[0])
        width_pct = max(25.0, min(96.0, (fig_norm_w / max(container_norm_w, 0.14)) * 100.0))
        if asset is not None:
            if asset.route == "L3_cetz" and asset.code:
                _, cetz_body = _split_cetz_imports(asset.code)
                inner = cetz_body or asset.code
            elif asset.asset_path:
                rel = (
                    _stage_asset_relative(asset.asset_path, workdir, block.id)
                    if workdir is not None
                    else Path(asset.asset_path).name
                )
                inner = f'#image("{rel}", width: {width_pct:.1f}%)'

        return (
            "#block(above: 0.35em, below: 0.2em, width: 100%)[\n"
            "  #layout(avail => {\n"
            f"    let raw_fig = [{inner}]\n"
            "    let raw_sz = measure(raw_fig, width: avail.width)\n"
            "    let fig = if raw_sz.width > avail.width and raw_sz.width > 0pt {\n"
            "      let k = avail.width / raw_sz.width * 100%\n"
            "      scale(x: k, y: k, reflow: true)[#raw_fig]\n"
            "    } else { raw_fig }\n"
            "    let sz = measure(fig, width: avail.width)\n"
            "    let x_off = calc.max(0pt, (avail.width - sz.width) / 2)\n"
            f'    [#context [#metadata((id: "{block.id}", pos: here().position(), x_offset: x_off, size: (width: sz.width, height: sz.height))) <fullcr-anchor>]]\n'
            "    align(center)[#fig]\n"
            "  })\n"
            "]\n"
        )

    return ""


def _render_bands_typst(
    bands: list[dict[str, Any]],
    figures: dict[str, FigureAsset],
    fonts: dict[str, str],
    workdir: Path | None,
    container_norm_w: float = 0.86,
) -> str:
    chunks: list[str] = []
    for band in bands:
        kind = band["kind"]
        if kind == "flow":
            for b in band["blocks"]:
                chunks.append(_render_block_typst(b, figures, fonts, workdir, container_norm_w=container_norm_w))
        elif kind == "side_by_side":
            left_fr = f"{band['left_ratio']:.3f}fr"
            right_fr = f"{band['right_ratio']:.3f}fr"
            l_w = max(0.14, container_norm_w * float(band["left_ratio"]))
            r_w = max(0.14, container_norm_w * float(band["right_ratio"]))
            left_body = "\n".join(
                _render_block_typst(b, figures, fonts, workdir, container_norm_w=l_w) for b in band["left"]
            )
            right_body = "\n".join(
                _render_block_typst(b, figures, fonts, workdir, container_norm_w=r_w) for b in band["right"]
            )
            chunks.append(
                "#block(width: 100%, above: 0.3em, below: 0.3em)[\n"
                "  #grid(\n"
                f"    columns: ({left_fr}, {right_fr}),\n"
                "    column-gutter: 8pt,\n"
                "    align: (top + left, horizon + center),\n"
                f"    [\n{left_body}\n    ],\n"
                f"    [\n{right_body}\n    ],\n"
                "  )\n"
                "]\n"
            )
        elif kind == "multi_column":
            left_col = band.get("left")
            right_col = band.get("right")
            if left_col is not None and right_col is not None:
                half_w = container_norm_w * 0.48
                left_bands = solve_layout_bands(left_col, allow_multi_column=False)
                right_bands = solve_layout_bands(right_col, allow_multi_column=False)
                left_typ = _render_bands_typst(left_bands, figures, fonts, workdir, container_norm_w=half_w)
                right_typ = _render_bands_typst(right_bands, figures, fonts, workdir, container_norm_w=half_w)
                chunks.append(
                    "#block(width: 100%)[\n"
                    "  #grid(\n"
                    "    columns: (1fr, 1fr),\n"
                    "    column-gutter: 16pt,\n"
                    "    align: (top + left, top + left),\n"
                    f"    [\n{left_typ}\n    ],\n"
                    f"    [\n{right_typ}\n    ],\n"
                    "  )\n"
                    "]\n"
                )
            else:
                inner = "\n".join(
                    _render_block_typst(b, figures, fonts, workdir, container_norm_w=container_norm_w * 0.48)
                    for b in band["blocks"]
                )
                chunks.append(f"#columns({band['columns']}, gutter: 12pt)[\n{inner}\n]\n")
    return "\n".join(chunks)


def render_page_typst(
    page_ir: PageIR,
    figures: dict[str, FigureAsset],
    font_size_pt: float = 10.5,
    leading_em: float = 0.65,
    page_size_mm: tuple[float, float] | None = None,
    workdir: Path | None = None,
    typst_bin: str = "typst",
) -> str:
    """Render a PageIR + resolved figures into a complete Typst source document."""
    fonts = select_cjk_fonts(typst_bin)
    if page_size_mm is not None:
        w_mm, h_mm = page_size_mm
    else:
        w_mm, h_mm = compute_page_size_mm(page_ir.page_meta.aspect_ratio)

    headers = [b for b in page_ir.blocks if b.type == "header"]
    footers = [b for b in page_ir.blocks if b.type == "footer"]
    page_nums = [b for b in page_ir.blocks if b.type == "page_number"]

    header_expr = "none"
    if headers:
        h_txt = render_inline_text_to_typst("  ".join(b.content for b in headers))
        h_align = headers[0].align if headers[0].align in {"left", "center", "right"} else "right"
        header_expr = (
            f'block(width: 100%, stroke: (bottom: 0.4pt + black), inset: (bottom: 3pt))['
            f'#align({h_align})[#text(size: 0.82em, font: "{fonts["serif"]}")[{h_txt}]]]'
        )

    footer_expr = "none"
    if page_nums or footers:
        f_parts = [b.content for b in footers] + [b.content for b in page_nums]
        f_txt = render_inline_text_to_typst("  ".join(f_parts))
        raw_f_align = (page_nums[0] if page_nums else footers[0]).align
        f_align = raw_f_align if raw_f_align in {"left", "center", "right"} else "center"
        footer_expr = f'align({f_align})[#text(size: 0.85em)[{f_txt}]]'

    imports: list[str] = []
    has_cetz_import = False
    has_zap_import = False
    needs_cetz = False
    needs_zap = False
    for a in figures.values():
        if a.route == "L3_cetz":
            needs_cetz = True
            if a.code:
                fig_imports, body = _split_cetz_imports(a.code)
                for imp in fig_imports:
                    if imp not in imports:
                        imports.append(imp)
                    if "@preview/cetz" in imp:
                        has_cetz_import = True
                    if "@preview/zap" in imp:
                        has_zap_import = True
                if re.search(r"(?:\bzap\.|@preview/zap)", body):
                    needs_zap = True
    if needs_cetz and not has_cetz_import:
        imports.insert(0, '#import "@preview/cetz:0.3.4"')
    if needs_zap and not has_zap_import:
        imports.append('#import "@preview/zap:0.6.0"')

    preamble = "\n".join(
        [
            *imports,
            "#set page(",
            f"  width: {w_mm:.1f}mm,",
            f"  height: {h_mm:.1f}mm,",
            "  margin: (top: 16mm, bottom: 14mm, left: 14mm, right: 14mm),",
            f"  header: {header_expr},",
            f"  footer: {footer_expr},",
            "  fill: white,",
            ")",
            f'#set text(font: ("Times New Roman", "{fonts["serif"]}"), size: {font_size_pt:.2f}pt, lang: "zh")',
            f"#set par(leading: {leading_em:.2f}em, spacing: {max(0.42, leading_em * 0.88):.2f}em, justify: true)",
            '#show math.equation: set text(font: "New Computer Modern Math")',
            "",
        ]
    )

    bands = solve_layout_bands(page_ir.blocks)
    body_typ = _render_bands_typst(bands, figures, fonts, workdir, container_norm_w=0.86)
    return preamble + body_typ


def _length_to_pt(raw: Any) -> float:
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    m = _LENGTH_PT_RE.match(s)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "pt":
        return val
    if unit == "mm":
        return val * 72.0 / 25.4
    if unit == "cm":
        return val * 72.0 / 2.54
    if unit == "in":
        return val * 72.0
    return val


def _query_anchors(typ_path: Path, workdir: Path, typst_bin: str = "typst") -> list[AnchorCoord]:
    try:
        proc = subprocess.run(
            [typst_bin, "query", "--root", str(workdir), str(typ_path), "<fullcr-anchor>"],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return []
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return []
    raw_items = json.loads(proc.stdout)
    anchors: list[AnchorCoord] = []
    for item in raw_items:
        val = item.get("value") if isinstance(item, dict) else None
        if not isinstance(val, dict):
            continue
        bid = str(val.get("id", "")).strip()
        pos = val.get("pos") or {}
        size = val.get("size")
        if not bid or not isinstance(pos, dict):
            continue
        w_pt = _length_to_pt(size["width"]) if isinstance(size, dict) and "width" in size else None
        h_pt = _length_to_pt(size["height"]) if isinstance(size, dict) and "height" in size else None
        x_pt = _length_to_pt(pos.get("x", "0pt")) + _length_to_pt(val.get("x_offset", "0pt"))
        anchors.append(
            AnchorCoord(
                block_id=bid,
                page=max(1, int(pos.get("page", 1))),
                x_pt=round(x_pt, 2),
                y_pt=round(_length_to_pt(pos.get("y", "0pt")), 2),
                width_pt=round(w_pt, 2) if w_pt is not None else None,
                height_pt=round(h_pt, 2) if h_pt is not None else None,
            )
        )
    return anchors


def run_stage5(
    page_ir: PageIR,
    figures: dict[str, FigureAsset],
    workdir: Path,
    config: FullCRConfig,
    page_size_mm: tuple[float, float] | None = None,
    base_font_pt: float = 10.5,
) -> tuple[Path, Path, list[AnchorCoord]]:
    """Compile PageIR into a single-page vector PDF via Typst (with Box-Fit safeguard) and query anchors."""
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    typ_path = workdir / "page.typ"
    raw_pdf_path = workdir / "raw_vector.pdf"

    # Box-Fit scale steps: 1.00, 0.96 (-4%), 0.92 (-8%); dense landscape sheets allow one extra 0.85 step
    scale_factors = [1.0, 0.96, 0.92][: config.max_boxfit_retries + 1]
    if page_ir.page_meta.aspect_ratio > 1.05 and config.max_boxfit_retries >= 2:
        scale_factors.append(0.85)
    last_err = ""

    for scale in scale_factors:
        font_pt = base_font_pt * scale
        leading_em = 0.65 if scale == 1.0 else (0.52 if scale > 0.94 else (0.42 if scale > 0.88 else 0.36))
        typ_src = render_page_typst(
            page_ir=page_ir,
            figures=figures,
            font_size_pt=font_pt,
            leading_em=leading_em,
            page_size_mm=page_size_mm,
            workdir=workdir,
            typst_bin=config.typst_bin,
        )
        typ_path.write_text(typ_src, encoding="utf-8")

        try:
            proc = subprocess.run(
                [config.typst_bin, "compile", "--root", str(workdir), str(typ_path), str(raw_pdf_path)],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Typst compile timed out after 60s") from exc
        if proc.returncode != 0:
            last_err = (proc.stderr or "") or (proc.stdout or "")
            raise RuntimeError(f"Typst compile failed: {last_err}")

        with pymupdf.open(raw_pdf_path) as doc:
            if doc.page_count <= 1:
                break

    anchors = _query_anchors(typ_path, workdir, typst_bin=config.typst_bin)
    (workdir / "anchors.json").write_text(
        json.dumps([a.model_dump() for a in anchors], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return typ_path, raw_pdf_path, anchors
