"""End-to-end tests exercising all 6 MCP tools via VisionRouter and server wrappers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from mcp_falcao_peregrino import server
from mcp_falcao_peregrino.router import VisionRouter


def _write_ui_pair(tmp_path: Path) -> tuple[Path, Path]:
    before = np.full((720, 1280, 3), (32, 36, 44), np.uint8)
    cv2.rectangle(before, (0, 0), (1280, 60), (48, 54, 66), -1)
    cv2.putText(before, "Status: READY", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 230, 140), 2)
    cv2.putText(before, "Line 14: ok", (80, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2)

    after = before.copy()
    cv2.rectangle(after, (70, 260), (540, 320), (40, 40, 190), -1)
    cv2.putText(after, "ERR_AUTH_401", (90, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    p_before = tmp_path / "before.png"
    p_after = tmp_path / "after.png"
    cv2.imwrite(str(p_before), before)
    cv2.imwrite(str(p_after), after)
    return p_before, p_after


def test_all_six_tools_e2e(tmp_path: Path) -> None:
    p_before, p_after = _write_ui_pair(tmp_path)

    # 1. inspect_image with compare_to
    ins = server.inspect_image(str(p_after), compare_to=str(p_before))
    assert ins.image_id
    assert ins.diff is not None
    assert ins.diff.changed_pixel_ratio > 0.0
    assert any("401" in e.text or "READY" in e.text for e in ins.elements)

    # 2. get_spatial_map reusing cached image_id
    smap = server.get_spatial_map(ins.image_id, width_chars=80)
    assert smap.image_id == ins.image_id
    assert "READY" in smap.spatial_map or "401" in smap.spatial_map

    # 3. zoom_inspect on region
    zoom = server.zoom_inspect(ins.image_id, "top-left", enhance_contrast=True)
    assert zoom.upscale_factor >= 1.0
    assert any("READY" in e.text or "401" in e.text for e in zoom.ocr_elements)

    # 4. get_scene_graph on simple geometric scene
    scene_path = tmp_path / "scene.png"
    scene = np.full((420, 600, 3), (245, 245, 245), np.uint8)
    cv2.rectangle(scene, (60, 80), (220, 240), (30, 40, 215), -1)
    cv2.putText(scene, "ALPHA", (90, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cv2.imwrite(str(scene_path), scene)

    sg = server.get_scene_graph(str(scene_path), extra_prompts=["red square"])
    assert sg.image_id
    assert any("ALPHA" in t.text for t in sg.ocr_texts)

    # 5. ask_visual (reusing cached Florence embedding!)
    ans = server.ask_visual(sg.image_id, "What color is the square?", verify_objects=["red square"])
    assert ans.image_id == sg.image_id
    assert len(ans.ocr_context) >= 1

    # 6. vectorize_region
    svg = server.vectorize_region(sg.image_id, mode="vtracer")
    assert not svg.rejected
    assert "<svg" in svg.svg
    assert "ALPHA" in svg.svg

    # Verify Florence vis cache was populated when Florence model is present
    router: VisionRouter = server.get_router()
    if router.hub.has_florence():
        stats = router.store.stats()
        assert stats["florence_embeddings_cached"] >= 1
