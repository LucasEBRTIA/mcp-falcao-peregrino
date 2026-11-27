"""Lightweight benchmark measuring Pass 1 and Pass 2 DirectML latencies and token footprints."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from mcp_falcao_peregrino.router import VisionRouter


def _make_ui_fixture(path: Path) -> None:
    img = np.full((1080, 1920, 3), (30, 34, 42), np.uint8)
    cv2.rectangle(img, (0, 0), (1920, 64), (44, 50, 62), -1)
    cv2.putText(img, "Falcao IDE - main.py", (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 240, 245), 2)
    cv2.rectangle(img, (1660, 12), (1860, 52), (220, 110, 40), -1)
    cv2.putText(img, "Run Tests", (1688, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(img, "Line 14: ValueError: invalid token budget", (80, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 95, 245), 2)
    cv2.putText(img, "Line 15: return fallback_response()", (80, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (190, 210, 220), 2)
    cv2.imwrite(str(path), img)


def _make_scene_fixture(path: Path) -> None:
    img = np.full((720, 960, 3), (235, 238, 242), np.uint8)
    cv2.rectangle(img, (80, 420), (880, 660), (60, 90, 140), -1)  # table
    cv2.rectangle(img, (220, 260), (340, 420), (45, 55, 210), -1)  # red mug
    cv2.circle(img, (640, 320), 75, (40, 165, 65), -1)  # green object
    cv2.putText(img, "COFFEE", (235, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.imwrite(str(path), img)


def main() -> None:
    router = VisionRouter()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ui_path = tmp_dir / "ui.png"
        scene_path = tmp_dir / "scene.png"
        _make_ui_fixture(ui_path)
        _make_scene_fixture(scene_path)

        t0 = time.perf_counter()
        ins_ui = router.inspect_image(str(ui_path))
        dt_ui = int((time.perf_counter() - t0) * 1000)

        t1 = time.perf_counter()
        smap = router.get_spatial_map(ins_ui.image_id)
        dt_map = int((time.perf_counter() - t1) * 1000)

        t2 = time.perf_counter()
        zoom = router.zoom_inspect(ins_ui.image_id, "top-left")
        dt_zoom = int((time.perf_counter() - t2) * 1000)

        t3 = time.perf_counter()
        sg = router.get_scene_graph(str(scene_path))
        dt_sg = int((time.perf_counter() - t3) * 1000)

        t4 = time.perf_counter()
        ans = router.ask_visual(sg.image_id, "What color is the rectangle on the table?")
        dt_ask = int((time.perf_counter() - t4) * 1000)

        t5 = time.perf_counter()
        svg = router.vectorize_region(sg.image_id)
        dt_svg = int((time.perf_counter() - t5) * 1000)

        report = {
            "models_dir": str(router.models_dir),
            "pass1_ui_inspect_ms": dt_ui,
            "pass1_ui_compact_tokens_approx": len(ins_ui.compact_text) // 4,
            "pass2_spatial_map_ms": dt_map,
            "pass2_spatial_map_tokens_approx": len(smap.spatial_map) // 4,
            "pass2_zoom_ms": dt_zoom,
            "pass2_scene_graph_ms": dt_sg,
            "pass2_ask_visual_cached_vis_ms": dt_ask,
            "pass2_ask_answer": ans.vqa_answer,
            "pass2_vectorize_ms": dt_svg,
            "pass2_svg_tokens_approx": svg.estimated_tokens,
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
