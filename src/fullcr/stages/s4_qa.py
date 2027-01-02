from __future__ import annotations

import difflib
import json
import logging
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from fullcr.config import FullCRConfig
from fullcr.flash_client import FlashAPIError, FlashClientProtocol
from fullcr.schema import (
    ContentAnnotation,
    OcrPatch,
    PageIR,
    QAResult,
    ReaderNote,
    RollingContext,
)

logger = logging.getLogger(__name__)

_ALLOWED_QA_CATEGORIES = {
    "ink_obscured",
    "formula_consistency",
    "possible_erratum",
    "terminology_or_ref",
}

_TEXT_BEARING_TYPES = {
    "paragraph",
    "title",
    "header",
    "footer",
    "page_number",
    "figure_caption",
    "pseudocode",
}

_LAYOUT_FLUFF_RE = re.compile(
    r"(排版|页边距|边距|字号|行距|字体模糊|字体清晰|清晰度|模糊度|分辨率|对齐|缩进|OCR\s*(?:识别|漏识|误识|置信度)|扫描质量|\blayout\b|\bmargin\b|\bspacing\b|\bfont\b|\bblurry\b)",
    re.IGNORECASE,
)

_LATEX_CMD_RE = re.compile(r"\\(?:dot|ddot|bar|hat|vec|tilde|mathrm|mathbf|text)\{([^}]*)\}")
_TAG_STRIP_RE = re.compile(r"\s*\\tag\{[^}]*\}\s*$")
_SYMBOL_DEF_RE = re.compile(r"([\u4e00-\u9fff]{2,8})\s*([A-Za-z](?:_[A-Za-z0-9]+)?)")
_ID_SPLIT_RE = re.compile(r"^([a-z]+)0*(\d+)$")


def _resolve_block_id(raw_id: str, valid_block_ids: set[str]) -> str:
    """Resolve exact or separator/zero-padded variants (e.g. 'b004'/'B-4' -> 'b_004') uniquely."""
    cleaned = raw_id.strip()
    if not cleaned:
        return ""
    if cleaned in valid_block_ids:
        return cleaned

    def _canon(s: str) -> str:
        c = re.sub(r"[\s_\-]+", "", s).lower()
        m = _ID_SPLIT_RE.match(c)
        return f"{m.group(1)}:{int(m.group(2))}" if m else c

    target = _canon(cleaned)
    matches = [vid for vid in valid_block_ids if _canon(vid) == target]
    return matches[0] if len(matches) == 1 else cleaned


def _has_balanced_braces(text: str) -> bool:
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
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


def _strip_math_decorations(latex: str) -> str:
    prev = latex
    for _ in range(3):
        nxt = _LATEX_CMD_RE.sub(r"\1", prev)
        if nxt == prev:
            break
        prev = nxt
    return re.sub(r"\s+", "", prev)


def validate_and_apply_patches(
    page_ir: PageIR,
    patches: list[OcrPatch],
) -> tuple[PageIR, list[dict[str, Any]]]:
    """Validate and apply safe OCR restoration patches to a copy of PageIR, logging every decision."""
    patched = page_ir.model_copy(deep=True)
    block_map = {b.id: b for b in patched.blocks}
    audit_entries: list[dict[str, Any]] = []
    drop_ids: set[str] = set()

    for patch in patches:
        entry: dict[str, Any] = {
            "block_id": patch.block_id,
            "field": patch.field,
            "visual_evidence": patch.visual_evidence,
            "old_value": patch.old_value,
            "new_value": patch.new_value,
        }
        blk = block_map.get(patch.block_id)
        if blk is None:
            entry["status"] = "rejected:unknown_block_id"
            audit_entries.append(entry)
            continue

        if patch.field == "drop_block":
            if not blk.is_margin_candidate:
                entry["status"] = "rejected:drop_non_margin_block"
                audit_entries.append(entry)
                continue
            drop_ids.add(blk.id)
            entry["status"] = "applied"
            audit_entries.append(entry)
            continue

        if patch.field == "latex":
            if blk.type != "display_math":
                entry["status"] = "rejected:latex_on_non_math_block"
                audit_entries.append(entry)
                continue
            new_val = patch.new_value.strip()
            if not new_val or not _has_balanced_braces(new_val):
                entry["status"] = "rejected:unbalanced_latex"
                audit_entries.append(entry)
                continue
            base_old = _strip_math_decorations(blk.latex or blk.content)
            if not base_old:
                entry["status"] = "rejected:empty_math_baseline"
                audit_entries.append(entry)
                continue
            base_new = _strip_math_decorations(new_val)
            sim = difflib.SequenceMatcher(None, base_old, base_new).ratio()
            if sim < 0.70:
                entry["status"] = "rejected:excessive_math_rewrite"
                audit_entries.append(entry)
                continue
            blk.latex = new_val
            entry["status"] = "applied"
            audit_entries.append(entry)
            continue

        if patch.field == "content":
            if blk.type not in _TEXT_BEARING_TYPES:
                entry["status"] = "rejected:content_on_non_text_block"
                audit_entries.append(entry)
                continue
            new_val = patch.new_value.strip()
            old_val = blk.content.strip()
            if not new_val or not old_val:
                entry["status"] = "rejected:empty_content"
                audit_entries.append(entry)
                continue
            # Ensure inline math delimiters ($) and braces inside inline math stay balanced
            unescaped_dollars = len(re.findall(r"(?<!\\)\$", new_val))
            if unescaped_dollars % 2 != 0:
                entry["status"] = "rejected:unbalanced_inline_math"
                audit_entries.append(entry)
                continue
            for m_inline in re.finditer(r"\$([^$\n]+?)\$", new_val):
                if not _has_balanced_braces(m_inline.group(1)):
                    entry["status"] = "rejected:unbalanced_inline_math_braces"
                    audit_entries.append(entry)
                    break
            else:
                sim = difflib.SequenceMatcher(None, old_val, new_val).ratio()
                if sim < 0.75:
                    entry["status"] = "rejected:excessive_rewrite"
                    audit_entries.append(entry)
                    continue
                blk.content = new_val
                entry["status"] = "applied"
                audit_entries.append(entry)
            continue

        entry["status"] = "rejected:unsupported_field"
        audit_entries.append(entry)

    if drop_ids:
        patched.blocks = [b for b in patched.blocks if b.id not in drop_ids]
        for idx, b in enumerate(patched.blocks):
            b.reading_order = idx

    return patched, audit_entries


def sanitize_qa_annotations(
    raw_annotations: list[dict[str, Any]],
    valid_block_ids: set[str],
) -> list[ContentAnnotation]:
    """Filter raw Flash annotations to strict 4-category, content-only <=60-char notes."""
    out: list[ContentAnnotation] = []
    for item in raw_annotations:
        if not isinstance(item, dict):
            continue
        raw_target = str(item.get("target_block_id") or item.get("block_id") or item.get("id") or "").strip()
        target_id = _resolve_block_id(raw_target, valid_block_ids)
        cat = str(item.get("category", "")).strip()
        note = str(item.get("note", "")).strip()
        if target_id not in valid_block_ids:
            continue
        if cat not in _ALLOWED_QA_CATEGORIES:
            continue
        if not note or _LAYOUT_FLUFF_RE.search(note):
            continue
        if len(note) > 60:
            note = note[:59].rstrip("，。；：、,. ") + "…"
        out.append(
            ContentAnnotation(
                target_block_id=target_id,
                category=cat,  # type: ignore[arg-type]
                note=note,
            )
        )
    return out


def _sanitize_reader_notes(
    raw_notes: list[dict[str, Any]],
    valid_block_ids: set[str],
) -> list[ReaderNote]:
    out: list[ReaderNote] = []
    fallback_id = min(valid_block_ids) if valid_block_ids else "b_001"
    for item in raw_notes:
        if not isinstance(item, dict):
            continue
        text = str(item.get("transcribed_note", "")).strip()
        if not text:
            continue
        raw_nearest = str(item.get("nearest_block_id") or item.get("block_id") or "").strip()
        nearest = _resolve_block_id(raw_nearest, valid_block_ids)
        if nearest not in valid_block_ids:
            nearest = fallback_id
        side = str(item.get("side", "right")).strip().lower()
        if side not in {"left", "right", "top", "bottom"}:
            side = "right"
        out.append(
            ReaderNote(
                nearest_block_id=nearest,
                side=side,  # type: ignore[arg-type]
                transcribed_note=text,
            )
        )
    return out


def update_rolling_context(context: RollingContext, page_ir: PageIR) -> RollingContext:
    """Record equation numbers and brief symbol definitions from page_ir for multi-page QA."""
    eq_refs = list(context.equation_refs)
    symbols = dict(context.symbols)

    for b in page_ir.blocks:
        if b.equation_number and b.equation_number not in eq_refs:
            eq_refs.append(b.equation_number)
        if b.type == "paragraph" and b.content:
            for m in _SYMBOL_DEF_RE.finditer(b.content):
                term, sym = m.group(1), m.group(2)
                if sym not in symbols and len(symbols) < 30:
                    symbols[sym] = term

    return RollingContext(
        equation_refs=eq_refs[-30:],
        symbols=symbols,
    )


_QA_SYSTEM_PROMPT = (
    "你是严谨的理工科教材数字化质量核查专家。请对照压缩后的展平书页原图与本地 OCR 解析的 PageIR JSON，执行三项严格分离的任务：\n"
    "1) ocr_patches：仅对对照原图确凿可见的纯印刷 OCR 漏识/错字提出最小补丁（如漏掉的相量点号 \\dot{U}/\\dot{I}、误识的希腊字母/上下标如 \\mu/n/r/\\pi -> \\gamma x 或 Z_i -> Z_2/Z_c、汉字错别字如“人射波”->“入射波”、或需移除被误当正文读入的页边手写块 field='drop_block'）。若黑笔涂点导致 OCR 识别出明显不可能的乱码符号（如运算符被误识为 \\bullet 或“且”），可在 ocr_patches 中恢复底层的正确印刷符号并同时在 content_annotations 中添加 ink_obscured 批注提示读者。严禁改写作者措辞，严禁静默修改原书印刷勘误。\n"
    "   每条元素必须严格原样保留 PageIR 中的 id（含下划线如 b_004），display_math 块仅使用 field='latex'（勿重复修改 content），使用字段：{\"block_id\": \"来自PageIR的完整id\", \"field\": \"latex\"|\"content\"|\"drop_block\", \"old_value\": \"原块完整字符串\", \"new_value\": \"修正后的完整字符串\", \"visual_evidence\": \"原图可见依据\"}\n"
    "2) content_annotations：仅针对实质性内容问题输出简短批注（每条 note 严格 <=60 汉字！）。重点核查原图中被黑笔涂黑涂改的符号/数字（category='ink_obscured'）、公式正负号前后矛盾（category='formula_consistency'）、疑似原书印刷勘误（category='possible_erratum'）、引用编号核对（category='terminology_or_ref'）。严禁输出任何排版/字号/边距/清晰度/OCR调试废话。若整页无实质内容问题则返回 []。\n"
    "   每条元素必须严格原样保留 PageIR 中的 id（含下划线如 b_006），使用字段：{\"target_block_id\": \"来自PageIR的完整id\", \"category\": \"ink_obscured\"|\"formula_consistency\"|\"possible_erratum\"|\"terminology_or_ref\", \"note\": \"<=60字简短内容批注\"}\n"
    "3) reader_notes：仅转写写在页边空白或段间的独立手写文字笔记或推导（纯铅笔下划线、画圈等无文字标记忽略）。\n"
    "   每条元素必须严格使用字段：{\"nearest_block_id\": \"来自PageIR的完整id\", \"side\": \"left\"|\"right\"|\"top\"|\"bottom\", \"transcribed_note\": \"手写笔记内容\"}\n"
    "严格返回 JSON 对象：{\"ocr_patches\": [...], \"content_annotations\": [...], \"reader_notes\": [...]}"
)


def _normalize_raw_patches(raw_items: list[Any], page_ir: PageIR) -> list[OcrPatch]:
    """Normalize minor LLM key/ID aliases, coerce display_math content->latex, and deduplicate."""
    block_map = {b.id: b for b in page_ir.blocks}
    valid_ids = set(block_map.keys())
    out: list[OcrPatch] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for p in raw_items:
        if not isinstance(p, dict):
            continue
        raw_bid = str(p.get("block_id") or p.get("id") or "").strip()
        bid = _resolve_block_id(raw_bid, valid_ids)
        field = str(p.get("field") or "content").strip()
        old_val = str(p.get("old_value") if "old_value" in p else p.get("old", ""))
        new_val = str(p.get("new_value") if "new_value" in p else p.get("new", ""))
        evidence = str(p.get("visual_evidence") or p.get("patch") or p.get("reason") or "").strip()
        if not bid or not evidence:
            continue

        blk = block_map.get(bid)
        if blk is not None and blk.type == "display_math" and field == "content":
            field = "latex"
            old_val = _TAG_STRIP_RE.sub("", old_val).strip()
            new_val = _TAG_STRIP_RE.sub("", new_val).strip()

        if blk is not None and field in {"latex", "content"} and old_val and new_val:
            current = (blk.latex or "") if field == "latex" else blk.content
            if current and old_val != current and current.count(old_val) == 1:
                new_val = current.replace(old_val, new_val, 1)
                old_val = current

        dedup_key = (bid, field, new_val.strip())
        if dedup_key in seen_keys:
            continue

        try:
            patch_obj = OcrPatch(
                block_id=bid,
                field=field,  # type: ignore[arg-type]
                old_value=old_val,
                new_value=new_val,
                visual_evidence=evidence,
            )
            seen_keys.add(dedup_key)
            out.append(patch_obj)
        except ValidationError as exc:
            logger.debug("Skipping malformed OCR patch %r: %s", p, exc)
    return out


def run_stage4(
    page_ir: PageIR,
    dewarped_orig_path: Path,
    workdir: Path,
    config: FullCRConfig,
    flash_client: FlashClientProtocol | None,
    rolling_context: RollingContext | None = None,
) -> tuple[PageIR, QAResult, RollingContext]:
    """Run Stage 4 content-only QA, apply safe OCR patches, and persist audit + QA artifacts."""
    workdir.mkdir(parents=True, exist_ok=True)
    ctx = rolling_context or RollingContext()

    if config.offline or flash_client is None:
        empty_qa = QAResult()
        next_ctx = update_rolling_context(ctx, page_ir)
        (workdir / "patched_ir.json").write_text(page_ir.model_dump_json(indent=2), encoding="utf-8")
        (workdir / "audit.json").write_text("[]", encoding="utf-8")
        (workdir / "qa_annotations.json").write_text(empty_qa.model_dump_json(indent=2), encoding="utf-8")
        return page_ir, empty_qa, next_ctx

    compact_blocks: list[dict[str, Any]] = []
    for b in page_ir.blocks:
        item: dict[str, Any] = {
            "id": b.id,
            "type": b.type,
            "is_margin_candidate": b.is_margin_candidate,
        }
        if b.type == "display_math":
            item["latex"] = b.latex
            if b.equation_number:
                item["equation_number"] = b.equation_number
        else:
            item["content"] = b.content
        compact_blocks.append(item)
    ctx_str = ctx.to_compact_text()
    user_prompt = (
        (f"跨页上下文：\n{ctx_str}\n\n" if ctx_str else "")
        + "本页 PageIR 块列表：\n"
        + json.dumps(compact_blocks, ensure_ascii=False, indent=2)
    )

    try:
        raw_resp = flash_client.generate_json(
            _QA_SYSTEM_PROMPT,
            user_prompt,
            images=[dewarped_orig_path],
            max_image_side=config.qa_image_max_side,
        )
    except FlashAPIError as exc:
        logger.warning("Stage 4 Flash QA failed (%s); preserving unpatched PageIR.", exc)
        empty_qa = QAResult()
        next_ctx = update_rolling_context(ctx, page_ir)
        (workdir / "patched_ir.json").write_text(page_ir.model_dump_json(indent=2), encoding="utf-8")
        (workdir / "audit.json").write_text(
            json.dumps([{"status": "error:flash_api", "detail": str(exc)}], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (workdir / "qa_annotations.json").write_text(empty_qa.model_dump_json(indent=2), encoding="utf-8")
        return page_ir, empty_qa, next_ctx

    raw_patches = _normalize_raw_patches(raw_resp.get("ocr_patches") or [], page_ir)

    patched_ir, audit_entries = validate_and_apply_patches(page_ir, raw_patches)
    applied_patches = [
        patch
        for patch, audit in zip(raw_patches, audit_entries, strict=True)
        if audit.get("status") == "applied"
    ]
    valid_ids = {b.id for b in patched_ir.blocks}

    content_annotations = sanitize_qa_annotations(
        raw_resp.get("content_annotations") or [],
        valid_ids,
    )
    reader_notes = _sanitize_reader_notes(
        raw_resp.get("reader_notes") or [],
        valid_ids,
    )

    qa_result = QAResult(
        ocr_patches=applied_patches,
        content_annotations=content_annotations,
        reader_notes=reader_notes,
    )
    next_ctx = update_rolling_context(ctx, patched_ir)

    (workdir / "patched_ir.json").write_text(patched_ir.model_dump_json(indent=2), encoding="utf-8")
    (workdir / "audit.json").write_text(
        json.dumps(audit_entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (workdir / "qa_annotations.json").write_text(qa_result.model_dump_json(indent=2), encoding="utf-8")

    return patched_ir, qa_result, next_ctx
