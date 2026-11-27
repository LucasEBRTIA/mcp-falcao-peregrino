"""Integration tests against real ONNX models shared from ../mcp-coruja/models."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from mcp_falcao_peregrino.config import FalcaoSettings, resolve_models_dir
from mcp_falcao_peregrino.engines.providers import ModelHub


@pytest.fixture(scope="module")
def hub() -> ModelHub:
    models_dir = resolve_models_dir(FalcaoSettings())
    return ModelHub(models_dir)


def test_ocr_and_zoom_super_resolution(hub: ModelHub) -> None:
    from mcp_falcao_peregrino.engines.ocr_engine import preprocess_for_zoom

    img = np.full((120, 320, 3), (255, 255, 255), np.uint8)
    cv2.putText(img, "ERR_TIMEOUT_408", (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)

    proc, scale = preprocess_for_zoom(img, upscale=True, enhance_contrast=True)
    assert scale > 1.0
    texts = hub.get_ocr().run(proc, min_conf=0.4, scale_back=scale)
    joined = " ".join(t["txt"] for t in texts)
    assert "408" in joined


def test_florence_cached_vis_grounding_and_vqa(hub: ModelHub) -> None:
    florence = hub.get_florence()
    if florence is None:
        pytest.skip("Florence-2 ONNX weights not found in models_dir")

    img = np.full((480, 640, 3), (245, 245, 245), np.uint8)
    cv2.rectangle(img, (60, 80), (240, 260), (30, 30, 220), -1)  # red square
    cv2.circle(img, (460, 200), 80, (220, 90, 30), -1)  # blue circle

    vis = florence.encode_image(img)
    assert vis.shape == (1, 577, 768)

    cap = florence.caption(vis, detail="short")
    assert len(cap) > 4

    ans = florence.vqa(vis, "What color is the circle?")
    assert "blue" in ans.casefold()

    boxes = florence.phrase_grounding(vis, "red square, blue circle", (640, 480))
    assert len(boxes) >= 1


def test_owl_open_detector_counts(hub: ModelHub) -> None:
    owl = hub.get_owl()
    if owl is None:
        pytest.skip("OWLv2 ONNX weights not found in models_dir")

    img = np.full((400, 600, 3), (255, 255, 255), np.uint8)
    cv2.rectangle(img, (40, 80), (180, 260), (20, 20, 210), -1)
    cv2.rectangle(img, (340, 80), (480, 260), (20, 20, 210), -1)
    dets = owl.detect(img, ["red rectangle"], min_conf=0.1)
    assert isinstance(dets, list)
