"""Tests for hybrid region addressing (ID, zone, grid:A1..D4, norm:..., [x,y,w,h])."""

from __future__ import annotations

import numpy as np
import pytest

from mcp_falcao_peregrino.models import VisualElement
from mcp_falcao_peregrino.vision.loader import CachedImage, resolve_region


def _entry() -> CachedImage:
    return CachedImage(
        image_id="abc123def456",
        source_label="mem.png",
        img_bgr=np.zeros((800, 1200, 3), dtype=np.uint8),
        width=1200,
        height=800,
        elements=[
            VisualElement(id="e1", kind="button", text="Save", box=[100, 50, 120, 40], confidence=0.95)
        ],
        grounded=[
            VisualElement(id="g1", kind="object", text="mug", box=[600, 400, 100, 120], confidence=0.8)
        ],
        owl_objects=[
            VisualElement(id="o1", kind="object", text="laptop", box=[200, 200, 300, 250], confidence=0.7)
        ],
    )


def test_resolve_named_zones_and_grid() -> None:
    entry = _entry()
    assert resolve_region(None, entry) == (0, 0, 1200, 800)
    assert resolve_region("top-right", entry) == (600, 0, 600, 400)
    assert resolve_region("grid:B2", entry) == (300, 200, 300, 200)
    assert resolve_region("grid:d4", entry) == (900, 600, 300, 200)
    assert resolve_region("norm:250,500,750,1000", entry) == (300, 400, 600, 400)


def test_resolve_ids_and_pixel_box_with_clamp() -> None:
    entry = _entry()
    assert resolve_region("e1", entry, pad=10) == (90, 40, 140, 60)
    assert resolve_region("g1", entry) == (600, 400, 100, 120)
    assert resolve_region("o1", entry) == (200, 200, 300, 250)
    assert resolve_region([1150, 760, 100, 100], entry) == (1150, 760, 50, 40)


def test_resolve_invalid_inputs() -> None:
    entry = _entry()
    with pytest.raises(ValueError):
        resolve_region("e999", entry)
    with pytest.raises(ValueError):
        resolve_region([1300, 100, 50, 50], entry)
    with pytest.raises(ValueError):
        resolve_region("norm:700,100,200,400", entry)
