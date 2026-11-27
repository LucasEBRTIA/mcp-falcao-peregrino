"""Tests for CIELAB visual pixel + structural element diff."""

from __future__ import annotations

import cv2
import numpy as np

from mcp_falcao_peregrino.models import VisualElement
from mcp_falcao_peregrino.vision.diff_visual import compare_images


def test_compare_images_detects_changed_region_and_elements() -> None:
    img_a = np.full((300, 400, 3), (240, 240, 240), np.uint8)
    cv2.rectangle(img_a, (30, 30), (150, 80), (200, 80, 40), -1)

    img_b = img_a.copy()
    cv2.rectangle(img_b, (220, 180), (360, 250), (40, 40, 220), -1)

    elems_a = [VisualElement(id="e1", kind="button", text="Save", box=[30, 30, 120, 50], confidence=0.9)]
    elems_b = [
        VisualElement(id="e1", kind="button", text="Save", box=[30, 30, 120, 50], confidence=0.9),
        VisualElement(id="e2", kind="text", text="Error", box=[220, 180, 140, 70], confidence=0.92),
    ]

    diff = compare_images(img_a, img_b, elems_a, elems_b, baseline_id="base1", current_id="curr2")
    assert diff.changed_pixel_ratio > 0.05
    assert len(diff.changed_regions) >= 1
    assert any(e.text == "Error" for e in diff.added_elements)
    assert diff.removed_ids == []
