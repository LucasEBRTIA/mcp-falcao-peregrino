"""Tests for deterministic archetype triage and CIELAB hex color extraction."""

from __future__ import annotations

import cv2
import numpy as np

from mcp_falcao_peregrino.vision.triage_and_colors import (
    bgr_to_hex_and_name,
    classify_archetype,
    dominant_box_color,
    extract_palette,
)


def test_bgr_to_hex_and_semantic_names() -> None:
    hex_red, name_red = bgr_to_hex_and_name(30, 30, 225)
    assert hex_red == "#E11E1E"
    assert "vermelho" in name_red

    hex_blue, name_blue = bgr_to_hex_and_name(230, 110, 40)
    assert hex_blue == "#286EE6"
    assert "azul" in name_blue

    hex_green, name_green = bgr_to_hex_and_name(70, 185, 45)
    assert hex_green == "#2DB946"
    assert "verde" in name_green


def test_extract_palette_and_dominant_box_color() -> None:
    img = np.full((200, 300, 3), (245, 245, 245), np.uint8)
    cv2.rectangle(img, (20, 30), (140, 150), (220, 60, 30), -1)  # blue box
    cv2.rectangle(img, (160, 30), (280, 150), (40, 40, 220), -1)  # red box

    palette = extract_palette(img, k=3)
    assert len(palette) >= 3
    names = {c.name for c in palette}
    assert "branco" in names
    assert any("azul" in n for n in names)
    assert any("vermelho" in n for n in names)

    box_swatch = dominant_box_color(img, [20, 30, 120, 120])
    assert "azul" in box_swatch.name
    assert box_swatch.hex.startswith("#")


def test_classify_archetypes() -> None:
    # 1. Small icon / diagram
    diag = np.full((256, 256, 3), (255, 255, 255), np.uint8)
    cv2.rectangle(diag, (30, 30), (110, 90), (220, 120, 30), 3)
    cv2.rectangle(diag, (140, 140), (220, 200), (40, 160, 60), 3)
    cv2.line(diag, (110, 60), (140, 170), (30, 30, 30), 2)
    assert classify_archetype(diag).archetype == "diagram_or_icon"

    # 2. UI screenshot (large dark IDE-like layout with axis-aligned panels)
    ui = np.full((900, 1440, 3), (30, 34, 42), np.uint8)
    cv2.rectangle(ui, (0, 0), (1440, 56), (48, 54, 66), -1)
    cv2.rectangle(ui, (0, 56), (260, 900), (38, 42, 52), -1)
    for y in range(100, 700, 36):
        cv2.rectangle(ui, (300, y), (900, y + 14), (175, 195, 210), -1)
    cv2.rectangle(ui, (1240, 12), (1410, 44), (210, 110, 40), -1)
    assert classify_archetype(ui).archetype in ("ui_screenshot", "chart_or_table")

    # 3. High-entropy textured photo-like image
    rng = np.random.default_rng(42)
    photo = rng.integers(0, 256, size=(360, 480, 3), dtype=np.uint8)
    photo = cv2.GaussianBlur(photo, (3, 3), 0.8)
    assert classify_archetype(photo).archetype == "photo_scene"
