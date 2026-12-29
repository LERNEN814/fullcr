from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


BlockType = Literal[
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

QACategory = Literal[
    "ink_obscured",
    "formula_consistency",
    "possible_erratum",
    "terminology_or_ref",
]

FigureRoute = Literal[
    "L3_cetz",
    "L3_svg",
    "L3_pseudocode",
    "L2_svg",
    "L2_raster",
]


def _validate_unit_bbox(v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = v
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"bbox must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, got {v}")
    return v


class FigureLabel(BaseModel):
    text: str = Field(min_length=1)
    bbox_rel: tuple[float, float, float, float]

    @field_validator("bbox_rel")
    @classmethod
    def check_bbox_rel(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        return _validate_unit_bbox(v)


class Block(BaseModel):
    id: str = Field(min_length=1)
    type: BlockType
    bbox_norm: tuple[float, float, float, float]
    reading_order: int = Field(ge=0)
    content: str = ""
    latex: str | None = None
    html_table: str | None = None
    font_size_rel: float = Field(default=1.0, gt=0.0)
    align: Literal["left", "center", "right", "justify"] = "left"
    caption_block_id: str | None = None
    is_margin_candidate: bool = False
    equation_number: str | None = None
    in_figure_spans: list[FigureLabel] = Field(default_factory=list)

    @field_validator("bbox_norm")
    @classmethod
    def check_bbox_norm(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        return _validate_unit_bbox(v)


class PageMeta(BaseModel):
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    aspect_ratio: float = Field(gt=0.0)
    margins_norm: tuple[float, float, float, float] = (0.08, 0.08, 0.08, 0.08)


class PageIR(BaseModel):
    page_idx: int = Field(default=0, ge=0)
    page_meta: PageMeta
    blocks: list[Block] = Field(default_factory=list)


class FigureAsset(BaseModel):
    block_id: str = Field(min_length=1)
    route: FigureRoute
    asset_path: str | None = None
    code: str | None = None
    in_figure_labels: list[FigureLabel] = Field(default_factory=list)
    fallback_reason: str | None = None


class OcrPatch(BaseModel):
    block_id: str = Field(min_length=1)
    field: Literal["content", "latex", "drop_block"]
    old_value: str = ""
    new_value: str = ""
    visual_evidence: str = Field(min_length=1)


class ContentAnnotation(BaseModel):
    target_block_id: str = Field(min_length=1)
    category: QACategory
    note: str = Field(min_length=1, max_length=60)

    @field_validator("note")
    @classmethod
    def strip_and_check_note(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("note must not be empty")
        if len(s) > 60:
            raise ValueError("note must be <= 60 characters")
        return s


class ReaderNote(BaseModel):
    nearest_block_id: str = Field(min_length=1)
    side: Literal["left", "right", "top", "bottom"] = "right"
    transcribed_note: str = Field(min_length=1)

    @field_validator("transcribed_note")
    @classmethod
    def strip_nonempty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("transcribed_note must not be empty")
        return s


class QAResult(BaseModel):
    ocr_patches: list[OcrPatch] = Field(default_factory=list)
    content_annotations: list[ContentAnnotation] = Field(default_factory=list)
    reader_notes: list[ReaderNote] = Field(default_factory=list)


class AnchorCoord(BaseModel):
    block_id: str = Field(min_length=1)
    page: int = Field(ge=1)
    x_pt: float
    y_pt: float
    width_pt: float | None = None
    height_pt: float | None = None


class RollingContext(BaseModel):
    equation_refs: list[str] = Field(default_factory=list)
    symbols: dict[str, str] = Field(default_factory=dict)

    def to_compact_text(self, max_chars: int = 800) -> str:
        parts: list[str] = []
        if self.equation_refs:
            parts.append("前页公式编号: " + ", ".join(self.equation_refs[-20:]))
        if self.symbols:
            sym_items = [f"{k}={v}" for k, v in list(self.symbols.items())[-20:]]
            parts.append("已知符号: " + "; ".join(sym_items))
        text = "\n".join(parts)
        return text[:max_chars]
