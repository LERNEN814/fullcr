import json
from pathlib import Path
from typing import Any

from fullcr.config import FullCRConfig
from fullcr.schema import Block, OcrPatch, PageIR, PageMeta, RollingContext
from fullcr.stages.s4_qa import (
    run_stage4,
    sanitize_qa_annotations,
    validate_and_apply_patches,
)


def _sample_ir() -> PageIR:
    return PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=1000, height_px=1400, aspect_ratio=1000 / 1400),
        blocks=[
            Block(
                id="b_001",
                type="paragraph",
                bbox_norm=(0.1, 0.1, 0.9, 0.2),
                reading_order=0,
                content="传输线上任一点的反射系数 N 定义为该点的反射波与入射波的电压相量或电流相量之比，即",
            ),
            Block(
                id="b_002",
                type="display_math",
                bbox_norm=(0.15, 0.25, 0.9, 0.33),
                reading_order=1,
                latex=r"I = \frac{1}{2Z_c}(U_1 + Z_c I_1)\mathrm{e}^{-\gamma x} - \frac{1}{2Z_c}(U_1 - Z_c I_1)\mathrm{e}^{\gamma x} = I^+ + I^-",
                equation_number="(17-41b)",
            ),
            Block(
                id="b_003",
                type="paragraph",
                bbox_norm=(0.01, 0.40, 0.08, 0.45),
                reading_order=2,
                content="注意负号",
                is_margin_candidate=True,
            ),
        ],
    )


def test_patch_validator_applies_safe_phasor_dot_and_blocks_prose_rewrite() -> None:
    ir = _sample_ir()
    patches = [
        OcrPatch(
            block_id="b_002",
            field="latex",
            old_value=ir.blocks[1].latex or "",
            new_value=r"\dot{I} = \frac{1}{2Z_c}(\dot{U}_1 + Z_c \dot{I}_1)\mathrm{e}^{-\gamma x} - \frac{1}{2Z_c}(\dot{U}_1 - Z_c \dot{I}_1)\mathrm{e}^{\gamma x} = \dot{I}^+ + \dot{I}^-",
            visual_evidence="原书清晰印有相量点号",
        ),
        OcrPatch(
            block_id="b_001",
            field="content",
            old_value=ir.blocks[0].content,
            new_value="这是一段被AI大幅改写且替换了全部措辞的新段落描述，完全不像原文。",
            visual_evidence="重写表述",
        ),
    ]
    patched, audit = validate_and_apply_patches(ir, patches)
    eq = next(b for b in patched.blocks if b.id == "b_002")
    para = next(b for b in patched.blocks if b.id == "b_001")

    assert r"\dot{I}" in (eq.latex or "")
    assert para.content == ir.blocks[0].content  # prose rewrite blocked
    statuses = {entry["block_id"]: entry["status"] for entry in audit}
    assert statuses["b_002"] == "applied"
    assert statuses["b_001"].startswith("rejected:")


def test_patch_validator_rejects_unknown_block_id_and_unbalanced_latex() -> None:
    ir = _sample_ir()
    patches = [
        OcrPatch(
            block_id="b_999",
            field="content",
            old_value="a",
            new_value="b",
            visual_evidence="unknown",
        ),
        OcrPatch(
            block_id="b_002",
            field="latex",
            old_value=ir.blocks[1].latex or "",
            new_value=r"\dot{I} = \frac{1}{2Z_c",
            visual_evidence="broken braces",
        ),
    ]
    patched, audit = validate_and_apply_patches(ir, patches)
    assert patched == ir
    assert all(a["status"].startswith("rejected:") for a in audit)


def test_patch_validator_drops_margin_handwriting_block_only_when_flagged() -> None:
    ir = _sample_ir()
    patches = [
        OcrPatch(
            block_id="b_003",
            field="drop_block",
            old_value="注意负号",
            new_value="",
            visual_evidence="页边空白手写笔记",
        ),
        OcrPatch(
            block_id="b_001",
            field="drop_block",
            old_value=ir.blocks[0].content,
            new_value="",
            visual_evidence="误删正文",
        ),
    ]
    patched, audit = validate_and_apply_patches(ir, patches)
    ids = {b.id for b in patched.blocks}
    assert "b_003" not in ids
    assert "b_001" in ids
    statuses = {a["block_id"]: a["status"] for a in audit}
    assert statuses["b_003"] == "applied"
    assert statuses["b_001"].startswith("rejected:")


def test_annotation_sanitizer_enforces_categories_60_char_limit_and_drops_layout_fluff() -> None:
    valid_ids = {"b_001", "b_002"}
    raw = [
        {
            "target_block_id": "b_002",
            "category": "ink_obscured",
            "note": "此处符号被黑笔涂改；按式(17-43)与(17-45)推导应为减号。",
        },
        {
            "target_block_id": "b_001",
            "category": "possible_erratum",
            "note": "这是一段非常冗长且超过六十个汉字上限的解释说明内容，我们需要确保净化器能够将其在六十字符以内干净截断并保留核心信息而不会直接导致整个页面崩溃失败。",
        },
        {
            "target_block_id": "b_001",
            "category": "layout_spacing",
            "note": "此处行距略宽",
        },
        {
            "target_block_id": "b_001",
            "category": "formula_consistency",
            "note": "当前页面排版边距略窄且字体清晰度一般，建议调整字号。",
        },
        {
            "target_block_id": "b_missing",
            "category": "ink_obscured",
            "note": "不存在的块",
        },
    ]
    cleaned = sanitize_qa_annotations(raw, valid_ids)
    assert len(cleaned) == 2
    assert cleaned[0].category == "ink_obscured"
    assert len(cleaned[1].note) <= 60
    assert cleaned[1].note.endswith("…")


def test_run_stage4_separates_content_annotations_and_reader_notes_and_updates_rolling_context(
    tmp_path: Path,
) -> None:
    ir = _sample_ir()
    orig_img = tmp_path / "dewarped_orig.png"
    orig_img.write_bytes(b"fake-img")
    seen_images: list[Path] = []

    class MockQAFlash:
        def generate_json(
            self,
            system_prompt: str,
            user_prompt: str,
            images: list[Path] | None = None,
            max_image_side: int = 1024,
        ) -> dict[str, Any]:
            seen_images.extend(images or [])
            return {
                "ocr_patches": [
                    {
                        "block_id": "b_002",
                        "field": "latex",
                        "old_value": ir.blocks[1].latex,
                        "new_value": r"\dot{I} = \frac{1}{2Z_c}(\dot{U}_1 + Z_c \dot{I}_1)\mathrm{e}^{-\gamma x} - \frac{1}{2Z_c}(\dot{U}_1 - Z_c \dot{I}_1)\mathrm{e}^{\gamma x} = \dot{I}^+ + \dot{I}^-",
                        "visual_evidence": "原图清晰印有相量点号",
                    },
                    {
                        "block_id": "b_003",
                        "field": "drop_block",
                        "old_value": "注意负号",
                        "new_value": "",
                        "visual_evidence": "左侧空白独立手写笔记",
                    },
                ],
                "content_annotations": [
                    {
                        "target_block_id": "b_002",
                        "category": "ink_obscured",
                        "note": "此处符号被黑笔涂改；按式(17-43)与(17-45)推导应为减号。",
                    }
                ],
                "reader_notes": [
                    {
                        "nearest_block_id": "b_002",
                        "side": "left",
                        "transcribed_note": "注意负号",
                    }
                ],
            }

    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False)
    patched_ir, qa_res, next_ctx = run_stage4(
        ir,
        orig_img,
        tmp_path / "work",
        cfg,
        MockQAFlash(),
        rolling_context=RollingContext(equation_refs=["(17-21)"]),
    )

    assert seen_images == [orig_img]
    assert len(qa_res.content_annotations) == 1
    assert len(qa_res.reader_notes) == 1
    assert qa_res.reader_notes[0].side == "left"
    assert all(b.id != "b_003" for b in patched_ir.blocks)
    assert "(17-41b)" in next_ctx.equation_refs
    assert (tmp_path / "work" / "patched_ir.json").exists()
    assert (tmp_path / "work" / "audit.json").exists()
    assert (tmp_path / "work" / "qa_annotations.json").exists()
    audit_data = json.loads((tmp_path / "work" / "audit.json").read_text(encoding="utf-8"))
    assert len(audit_data) == 2


def test_run_stage4_offline_returns_unchanged_ir_and_empty_qa(tmp_path: Path) -> None:
    ir = _sample_ir()
    orig_img = tmp_path / "dewarped_orig.png"
    orig_img.write_bytes(b"fake")
    cfg = FullCRConfig.from_env(offline=True)

    patched_ir, qa_res, ctx = run_stage4(ir, orig_img, tmp_path / "work", cfg, flash_client=None)
    assert patched_ir == ir
    assert qa_res.content_annotations == []
    assert qa_res.reader_notes == []
    assert "(17-41b)" in ctx.equation_refs


def test_stage4_hardening_applied_only_patches_block_type_guards_fluff_and_api_error_graceful(tmp_path: Path) -> None:
    """Important #6: only applied patches in QAResult, reject latex on paragraph / empty-baseline injection / broader fluff, survive FlashAPIError."""
    from fullcr.flash_client import FlashAPIError
    from fullcr.schema import Block, PageIR, PageMeta

    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=1000, height_px=1400, aspect_ratio=1000 / 1400),
        blocks=[
            Block(id="b_p", type="paragraph", bbox_norm=(0.1, 0.1, 0.9, 0.2), reading_order=0, content="正常正文"),
            Block(id="b_fig", type="figure", bbox_norm=(0.5, 0.3, 0.9, 0.5), reading_order=1),
        ],
    )
    bad_patches = [
        OcrPatch(block_id="b_p", field="latex", old_value="", new_value="x=1", visual_evidence="wrong block type"),
        OcrPatch(block_id="b_fig", field="content", old_value="", new_value="injected text", visual_evidence="inject into fig"),
        OcrPatch(block_id="b_p", field="content", old_value="正常正文", new_value="正常$x_{1正文", visual_evidence="unbalanced inline math"),
    ]
    patched, audit = validate_and_apply_patches(ir, bad_patches)
    assert patched == ir
    assert all(a["status"].startswith("rejected:") for a in audit)

    # Broader layout/OCR fluff rejection
    fluff = sanitize_qa_annotations(
        [
            {"target_block_id": "b_p", "category": "formula_consistency", "note": "字体模糊且OCR识别置信度低"},
            {"target_block_id": "b_p", "category": "possible_erratum", "note": "此处对齐与缩进略有偏差"},
        ],
        {"b_p"},
    )
    assert fluff == []

    # FlashAPIError degrades gracefully instead of crashing batch
    orig = tmp_path / "orig.png"
    orig.write_bytes(b"fake")

    class FailingFlash:
        def generate_json(self, *args, **kwargs):
            raise FlashAPIError("simulated 503")

    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False)
    out_ir, qa_res, _ = run_stage4(ir, orig, tmp_path / "err_work", cfg, FailingFlash())
    assert out_ir == ir
    assert qa_res.ocr_patches == []
    assert qa_res.content_annotations == []


def test_stage4_prompt_specifies_exact_json_fields_and_expands_substring_patches() -> None:
    """Live API fix: prompt must state exact field names and normalize substring patches cleanly."""
    from fullcr.stages.s4_qa import _QA_SYSTEM_PROMPT, _normalize_raw_patches

    for required_key in ("block_id", "old_value", "new_value", "visual_evidence", "target_block_id", "nearest_block_id"):
        assert required_key in _QA_SYSTEM_PROMPT

    ir = _sample_ir()
    raw = [
        {
            "id": "b_002",
            "field": "latex",
            "old": r"I = \frac{1}{2Z_c}",
            "new": r"\dot{I} = \frac{1}{2Z_c}",
            "patch": "补回左端漏掉的相量点",
        }
    ]
    normalized = _normalize_raw_patches(raw, ir)
    assert len(normalized) == 1
    assert normalized[0].block_id == "b_002"
    assert normalized[0].new_value.startswith(r"\dot{I} = \frac{1}{2Z_c}")
    patched, audit = validate_and_apply_patches(ir, normalized)
    assert audit[0]["status"] == "applied"
    assert (patched.blocks[1].latex or "").startswith(r"\dot{I}")


def test_stage4_resolves_normalized_block_ids_missing_underscore_for_patches_and_annotations(tmp_path: Path) -> None:
    """Real LLM responses occasionally emit 'b002'/'B-2' instead of 'b_002'; resolve uniquely while still rejecting unknown IDs."""
    ir = _sample_ir()
    orig = tmp_path / "orig.png"
    orig.write_bytes(b"fake")

    class NoUnderscoreFlash:
        def generate_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {
                "ocr_patches": [
                    {
                        "block_id": "b002",
                        "field": "latex",
                        "old_value": r"I = \frac{1}{2Z_c}",
                        "new_value": r"\dot{I} = \frac{1}{2Z_c}",
                        "visual_evidence": "原图清晰印有相量点",
                    },
                    {
                        "block_id": "b999",
                        "field": "content",
                        "old_value": "x",
                        "new_value": "y",
                        "visual_evidence": "不存在的块",
                    },
                ],
                "content_annotations": [
                    {
                        "target_block_id": "b002",
                        "category": "ink_obscured",
                        "note": "末项运算符被黑笔遮挡，按推导应为减号。",
                    },
                    {
                        "target_block_id": "b999",
                        "category": "ink_obscured",
                        "note": "无效目标块应被丢弃。",
                    },
                ],
                "reader_notes": [
                    {
                        "nearest_block_id": "b002",
                        "side": "left",
                        "transcribed_note": "复习重点",
                    }
                ],
            }

    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False)
    patched_ir, qa_res, _ = run_stage4(ir, orig, tmp_path / "norm_id_work", cfg, NoUnderscoreFlash())
    eq = next(b for b in patched_ir.blocks if b.id == "b_002")
    assert (eq.latex or "").startswith(r"\dot{I}")
    assert len(qa_res.ocr_patches) == 1
    assert qa_res.ocr_patches[0].block_id == "b_002"
    assert len(qa_res.content_annotations) == 1
    assert qa_res.content_annotations[0].target_block_id == "b_002"
    assert len(qa_res.reader_notes) == 1
    assert qa_res.reader_notes[0].nearest_block_id == "b_002"


def test_stage4_omits_redundant_content_for_display_math_and_normalizes_content_patch_on_math_block(
    tmp_path: Path,
) -> None:
    """display_math blocks must not send duplicate content to Flash, and content patches on display_math normalize/dedup to latex."""
    ir = _sample_ir()
    ir.blocks[1].content = (ir.blocks[1].latex or "") + r"\tag{17-41b}"
    orig = tmp_path / "orig.png"
    orig.write_bytes(b"fake")
    seen_prompt: list[str] = []

    class DupMathPatchFlash:
        def generate_json(self, system_prompt: str, user_prompt: str, images: list[Path] | None = None, max_image_side: int = 1024) -> dict[str, Any]:
            seen_prompt.append(user_prompt)
            return {
                "ocr_patches": [
                    {
                        "block_id": "b_002",
                        "field": "content",
                        "old_value": ir.blocks[1].content,
                        "new_value": r"\dot{I} = \frac{1}{2Z_c}(U_1 + Z_c I_1)\mathrm{e}^{-\gamma x} - \frac{1}{2Z_c}(U_1 - Z_c I_1)\mathrm{e}^{\gamma x} = I^+ + I^-\tag{17-41b}",
                        "visual_evidence": "原图左端为 \\dot{I}",
                    },
                    {
                        "block_id": "b_002",
                        "field": "latex",
                        "old_value": ir.blocks[1].latex,
                        "new_value": r"\dot{I} = \frac{1}{2Z_c}(U_1 + Z_c I_1)\mathrm{e}^{-\gamma x} - \frac{1}{2Z_c}(U_1 - Z_c I_1)\mathrm{e}^{\gamma x} = I^+ + I^-",
                        "visual_evidence": "原图左端为 \\dot{I}",
                    },
                ],
                "content_annotations": [],
                "reader_notes": [],
            }

    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False)
    patched_ir, qa_res, _ = run_stage4(ir, orig, tmp_path / "dedup_math", cfg, DupMathPatchFlash())

    # Prompt compact_blocks must omit redundant "content" for display_math
    payload_str = seen_prompt[0].split("本页 PageIR 块列表：\n", 1)[1]
    sent_blocks = json.loads(payload_str)
    math_sent = next(b for b in sent_blocks if b["id"] == "b_002")
    assert "content" not in math_sent
    assert "latex" in math_sent

    # Normalized & deduplicated into 1 applied latex patch (no rejected:content_on_non_text_block)
    audit = json.loads((tmp_path / "dedup_math" / "audit.json").read_text(encoding="utf-8"))
    assert len(audit) == 1
    assert audit[0]["status"] == "applied"
    assert audit[0]["field"] == "latex"
    assert r"\tag{" not in (patched_ir.blocks[1].latex or "")
    assert (patched_ir.blocks[1].latex or "").startswith(r"\dot{I}")
    assert len(qa_res.ocr_patches) == 1




