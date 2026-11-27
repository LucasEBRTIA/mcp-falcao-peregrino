"""Pydantic v2 response schemas for mcp-falcao-peregrino."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ColorSwatch(BaseModel):
    """Dominant color entry with exact hex, semantic Portuguese name, and coverage ratio."""

    hex: str
    name: str
    ratio: float = Field(ge=0.0, le=1.0)


class TriageResult(BaseModel):
    """Fast deterministic image classification and quality metrics (< 10 ms)."""

    archetype: Literal["ui_screenshot", "chart_or_table", "diagram_or_icon", "photo_scene"]
    width: int
    height: int
    sharpness: float
    contrast: float
    edge_hv_ratio: float
    color_entropy: float
    palette: list[ColorSwatch] = Field(default_factory=list)
    recommended_tools: list[str] = Field(default_factory=list)


class VisualElement(BaseModel):
    """Single OCR, UI, or grounded element with pixel bounding box."""

    id: str
    kind: Literal["button", "icon", "text", "object", "region"]
    text: str = ""
    box: list[int]  # [x, y, w, h]
    confidence: float
    color_hex: str | None = None
    color_name: str | None = None


class VisualDiffRegion(BaseModel):
    """Bounding box cluster of visual pixel changes between two images."""

    box: list[int]
    area_ratio: float


class VisualDiffResult(BaseModel):
    """Structured pixel + element difference between baseline and current image."""

    baseline_id: str
    current_id: str
    mean_delta_e: float
    changed_pixel_ratio: float
    changed_regions: list[VisualDiffRegion] = Field(default_factory=list)
    added_elements: list[VisualElement] = Field(default_factory=list)
    removed_ids: list[str] = Field(default_factory=list)
    moved_elements: list[dict[str, object]] = Field(default_factory=list)


class ImageInspection(BaseModel):
    """Pass 1 X-Ray summary returned by inspect_image."""

    image_id: str
    source: str
    triage: TriageResult
    summary: str
    elements: list[VisualElement] = Field(default_factory=list)
    truncated_elements: int = 0
    compact_text: str = ""
    diff: VisualDiffResult | None = None
    ms: int = 0


class SpatialMapResult(BaseModel):
    """2D ASCII grid reconstruction preserving visual alignment."""

    image_id: str
    region: list[int]
    width_chars: int
    element_count: int
    spatial_map: str
    ms: int = 0


class SceneEntity(BaseModel):
    """Entity detected in a scene with grounded coordinates, zone, depth hint, and color."""

    id: str
    label: str
    box: list[int]
    confidence: float
    zone: str
    depth_hint: Literal["primeiro_plano", "plano_medio", "fundo"]
    color_hex: str
    color_name: str
    source_engine: Literal["florence", "owlv2", "ocr"]


class SceneRelation(BaseModel):
    """Explicit spatial relation between two scene entities or OCR text."""

    subject_id: str
    predicate: Literal[
        "inside",
        "on_top_of",
        "below",
        "left_of",
        "right_of",
        "overlapping",
        "contains_text",
    ]
    object_id: str
    object_label: str = ""


class SceneGraphResult(BaseModel):
    """Structured JSON Scene Graph of an image or region."""

    image_id: str
    region: list[int]
    summary: str
    counts: dict[str, int] = Field(default_factory=dict)
    entities: list[SceneEntity] = Field(default_factory=list)
    relations: list[SceneRelation] = Field(default_factory=list)
    ocr_texts: list[VisualElement] = Field(default_factory=list)
    ms: int = 0


class ZoomResult(BaseModel):
    """Pass 2 foveated high-resolution crop inspection result."""

    image_id: str
    resolved_box: list[int]
    upscale_factor: float
    enhanced_contrast: bool
    palette: list[ColorSwatch] = Field(default_factory=list)
    ocr_elements: list[VisualElement] = Field(default_factory=list)
    description: str = ""
    compact_text: str = ""
    ms: int = 0


class VisualAnswer(BaseModel):
    """Grounded visual Q&A answer cross-checked against OCR and optional OWLv2."""

    image_id: str
    region: list[int]
    question: str
    vqa_answer: str
    grounded_evidence: list[VisualElement] = Field(default_factory=list)
    ocr_context: list[VisualElement] = Field(default_factory=list)
    verified_counts: dict[str, int] = Field(default_factory=dict)
    verified_detections: list[VisualElement] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    ms: int = 0


class SvgResult(BaseModel):
    """Semantic hybrid SVG output combining simplified geometry and OCR <text>."""

    image_id: str
    region: list[int]
    mode: Literal["vtracer", "contours", "rejected"]
    rejected: bool = False
    reason: str = ""
    estimated_tokens: int = 0
    truncated: bool = False
    svg: str = ""
    ms: int = 0
