"""Tests for 2D ASCII spatial grid reconstruction."""

from __future__ import annotations

from mcp_falcao_peregrino.models import VisualElement
from mcp_falcao_peregrino.vision.spatial_map import build_spatial_map


def test_spatial_map_preserves_rows_columns_and_controls() -> None:
    elements = [
        VisualElement(id="e1", kind="text", text="Dashboard", box=[20, 20, 120, 28], confidence=0.98),
        VisualElement(id="e2", kind="button", text="Export", box=[820, 18, 100, 32], confidence=0.91),
        VisualElement(id="e3", kind="icon", text="", box=[940, 18, 28, 28], confidence=0.82),
        VisualElement(id="e4", kind="text", text="Users", box=[40, 140, 80, 24], confidence=0.97),
        VisualElement(id="e5", kind="text", text="1,284", box=[500, 140, 80, 24], confidence=0.96),
    ]

    grid = build_spatial_map(elements, 1000, 400, width_chars=80, include_icons=True)
    lines = [ln for ln in grid.splitlines() if ln.strip()]
    assert len(lines) == 2
    assert "Dashboard" in lines[0]
    assert "[Export]" in lines[0]
    assert "(icon#e3)" in lines[0]
    assert lines[0].index("Dashboard") < lines[0].index("[Export]") < lines[0].index("(icon#e3)")
    assert "Users" in lines[1]
    assert "1,284" in lines[1]
    assert lines[1].index("Users") < lines[1].index("1,284")


def test_spatial_map_can_exclude_icons() -> None:
    elements = [
        VisualElement(id="e1", kind="icon", text="", box=[10, 10, 24, 24], confidence=0.8),
        VisualElement(id="e2", kind="text", text="OK", box=[60, 10, 40, 24], confidence=0.9),
    ]
    grid = build_spatial_map(elements, 400, 100, width_chars=60, include_icons=False)
    assert "(icon#e1)" not in grid
    assert "OK" in grid
