"""Tests for Scene Graph construction, zone mapping, color binding, and spatial relations."""

from __future__ import annotations

import cv2
import numpy as np

from mcp_falcao_peregrino.engines.florence_engine import parse_loc_boxes
from mcp_falcao_peregrino.models import VisualElement
from mcp_falcao_peregrino.vision.scene_graph import build_scene_graph


def test_scene_graph_infers_relations_and_real_colors() -> None:
    img = np.full((600, 800, 3), (240, 240, 240), np.uint8)
    # Table in lower half (brownish)
    cv2.rectangle(img, (100, 340), (700, 540), (50, 85, 135), -1)
    # Red mug sitting on top of the table
    cv2.rectangle(img, (220, 210), (320, 340), (35, 40, 215), -1)
    # Green box to the right of the mug
    cv2.rectangle(img, (480, 230), (600, 335), (45, 175, 55), -1)

    raw_entities = [
        {"id": "g1", "label": "mug", "box": [220, 210, 100, 130], "c": 0.9, "engine": "florence"},
        {"id": "g2", "label": "table", "box": [100, 340, 600, 200], "c": 0.88, "engine": "florence"},
        {"id": "g3", "label": "box", "box": [480, 230, 120, 105], "c": 0.85, "engine": "owlv2"},
    ]
    ocr_texts = [
        VisualElement(id="t1", kind="text", text="COFFEE", box=[235, 255, 65, 24], confidence=0.95)
    ]

    sg = build_scene_graph(
        img,
        image_id="scene123",
        region=[0, 0, 800, 600],
        summary="A red mug on a table next to a green box.",
        raw_entities=raw_entities,
        ocr_texts=ocr_texts,
    )

    assert sg.counts == {"mug": 1, "table": 1, "box": 1}
    mug = next(e for e in sg.entities if e.id == "g1")
    assert "vermelho" in mug.color_name

    predicates = {(r.subject_id, r.predicate, r.object_id) for r in sg.relations}
    assert ("g1", "on_top_of", "g2") in predicates
    assert ("g1", "left_of", "g3") in predicates
    assert ("g1", "contains_text", "t1") in predicates


def test_parse_loc_boxes_strips_special_tags_and_scene_graph_dedupes() -> None:
    parsed = parse_loc_boxes("<s>a woman<loc_100><loc_100><loc_500><loc_800>", 1000, 1000)
    assert parsed[0]["label"] == "a woman"

    img = np.full((500, 500, 3), (220, 220, 220), np.uint8)
    raw = [
        {"label": "A woman", "box": [100, 50, 250, 400], "c": 0.75, "engine": "florence"},
        {"label": "The woman", "box": [102, 52, 248, 398], "c": 0.75, "engine": "florence"},
        {"label": "woman", "box": [105, 55, 240, 390], "c": 0.42, "engine": "owlv2"},
    ]
    sg = build_scene_graph(
        img,
        image_id="dedup1",
        region=[0, 0, 500, 500],
        summary="A woman.",
        raw_entities=raw,
        ocr_texts=[],
    )
    assert len(sg.entities) == 1
    assert sg.entities[0].label == "A woman"
