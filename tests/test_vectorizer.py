"""Tests for semantic hybrid SVG vectorization (vtracer + OCR <text>) and photo guardrail."""

from __future__ import annotations

import cv2
import numpy as np

from mcp_falcao_peregrino.models import VisualElement
from mcp_falcao_peregrino.vision.vectorizer import vectorize_image


def test_vectorize_diagram_vtracer_and_contours_with_ocr_text() -> None:
    img = np.full((240, 420, 3), (255, 255, 255), np.uint8)
    cv2.rectangle(img, (20, 50), (160, 150), (220, 110, 30), -1)
    cv2.rectangle(img, (250, 50), (390, 150), (45, 165, 60), -1)
    cv2.arrowedLine(img, (162, 100), (248, 100), (30, 30, 30), 4)
    cv2.putText(img, "INPUT", (42, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(img, "OUTPUT", (268, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    ocr_elems = [
        VisualElement(id="s1", kind="text", text="INPUT", box=[40, 82, 85, 32], confidence=0.95),
        VisualElement(id="s2", kind="text", text="OUTPUT", box=[266, 82, 102, 32], confidence=0.95),
    ]

    res_vt = vectorize_image(img, ocr_elems, max_tokens=2000, mode="vtracer")
    assert not res_vt.rejected
    assert res_vt.mode == "vtracer"
    assert "<svg" in res_vt.svg
    assert ">INPUT</text>" in res_vt.svg
    assert ">OUTPUT</text>" in res_vt.svg
    assert res_vt.estimated_tokens <= 2000

    res_cnt = vectorize_image(img, ocr_elems, max_tokens=2000, mode="contours")
    assert not res_cnt.rejected
    assert res_cnt.mode == "contours"
    assert "<polygon " in res_cnt.svg
    assert ">INPUT</text>" in res_cnt.svg


def test_vectorize_rejects_noisy_photographic_image() -> None:
    rng = np.random.default_rng(7)
    photo = rng.integers(0, 256, size=(320, 320, 3), dtype=np.uint8)
    res = vectorize_image(photo, [], max_tokens=1500, mode="vtracer")
    assert res.rejected is True
    assert res.mode == "rejected"
    assert res.svg == ""
