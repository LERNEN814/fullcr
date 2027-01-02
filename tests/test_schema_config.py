from pathlib import Path

import pytest
from pydantic import ValidationError

from fullcr.config import FullCRConfig
from fullcr.schema import (
    AnchorCoord,
    Block,
    ContentAnnotation,
    FigureAsset,
    FigureLabel,
    OcrPatch,
    PageIR,
    PageMeta,
    QAResult,
    ReaderNote,
    RollingContext,
)


def test_config_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FULLCR_MINERU_BACKEND", raising=False)
    monkeypatch.setenv("FULLCR_FLASH_API_KEY", "test-key-123")
    monkeypatch.setenv("FULLCR_FLASH_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("FULLCR_FLASH_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("FULLCR_MODEL_CACHE_DIR", str(tmp_path / "models"))

    cfg = FullCRConfig.from_env()
    assert cfg.flash_api_key == "test-key-123"
    assert cfg.flash_model == "gemini-2.5-flash"
    assert cfg.flash_base_url == "https://example.invalid/v1"
    assert cfg.mineru_backend == "standard"
    assert FullCRConfig().mineru_backend == "standard"
    assert cfg.offline is False
    assert cfg.max_l3_retries == 2
    assert cfg.max_boxfit_retries == 2
    assert cfg.model_cache_dir == tmp_path / "models"


def test_page_ir_roundtrip_and_bbox_validation() -> None:
    all_types = [
        "header",
        "footer",
        "page_number",
        "title",
        "paragraph",
        "display_math",
        "table",
        "figure",
        "figure_caption",
        "pseudocode",
    ]
    blocks = [
        Block(
            id=f"b_{idx:03d}",
            type=btype,  # type: ignore[arg-type]
            bbox_norm=(0.1, 0.05 * idx, 0.9, 0.05 * idx + 0.04),
            reading_order=idx,
            content=f"sample-{btype}",
            in_figure_spans=[FigureLabel(text="Z_2", bbox_rel=(0.2, 0.2, 0.4, 0.4))]
            if btype == "figure"
            else [],
        )
        for idx, btype in enumerate(all_types)
    ]
    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=1500, height_px=2100, aspect_ratio=1500 / 2100),
        blocks=blocks,
    )
    restored = PageIR.model_validate_json(ir.model_dump_json())
    assert restored == ir
    assert restored.blocks[7].in_figure_spans[0].text == "Z_2"

    with pytest.raises(ValidationError):
        Block(
            id="bad_bbox",
            type="paragraph",
            bbox_norm=(0.6, 0.2, 0.4, 0.5),
            reading_order=0,
        )

    with pytest.raises(ValidationError):
        Block(
            id="oob_bbox",
            type="paragraph",
            bbox_norm=(-0.1, 0.2, 0.5, 0.5),
            reading_order=0,
        )


def test_content_annotation_enforces_category_and_60_char_cap() -> None:
    valid_categories = [
        "ink_obscured",
        "formula_consistency",
        "possible_erratum",
        "terminology_or_ref",
    ]
    for cat in valid_categories:
        ann = ContentAnnotation(
            target_block_id="b_001",
            category=cat,  # type: ignore[arg-type]
            note="此处符号被黑笔涂改；按式(17-43)与(17-45)推导应为减号。",
        )
        assert ann.category == cat

    with pytest.raises(ValidationError):
        ContentAnnotation(
            target_block_id="b_001",
            category="layout_warning",  # type: ignore[arg-type]
            note="边距略窄",
        )

    with pytest.raises(ValidationError):
        ContentAnnotation(
            target_block_id="b_001",
            category="ink_obscured",
            note="字" * 61,
        )


def test_reader_note_side_validation_and_auxiliary_models() -> None:
    for side in ("left", "right", "top", "bottom"):
        rn = ReaderNote(
            nearest_block_id="b_002",
            side=side,  # type: ignore[arg-type]
            transcribed_note="注意此处参考方向相反",
        )
        assert rn.side == side

    with pytest.raises(ValidationError):
        ReaderNote(
            nearest_block_id="b_002",
            side="center",  # type: ignore[arg-type]
            transcribed_note="笔记",
        )

    with pytest.raises(ValidationError):
        ReaderNote(
            nearest_block_id="b_002",
            side="left",
            transcribed_note="   ",
        )

    patch = OcrPatch(
        block_id="b_001",
        field="latex",
        old_value=r"U = I Z_2",
        new_value=r"\dot{U} = \dot{I} Z_2",
        visual_evidence="原图清晰印有相量点号",
    )
    asset = FigureAsset(
        block_id="b_007",
        route="L3_cetz",
        code="#cetz.canvas({})",
        in_figure_labels=[FigureLabel(text="Z_2", bbox_rel=(0.5, 0.4, 0.7, 0.6))],
    )
    anchor = AnchorCoord(block_id="b_007", page=1, x_pt=300.0, y_pt=400.0, width_pt=160.0, height_pt=90.0)
    qa = QAResult(ocr_patches=[patch], content_annotations=[], reader_notes=[])
    ctx = RollingContext(equation_refs=["(17-41a)", "(17-43)"], symbols={"Z_c": "特性阻抗"})
    assert qa.ocr_patches[0].block_id == "b_001"
    assert asset.route == "L3_cetz"
    assert anchor.width_pt == 160.0
    assert "Z_c" in ctx.symbols
