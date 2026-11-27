"""UI icon/element detector (OmniParser YOLOv8n ONNX) and OCR-to-UI fusion."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from mcp_falcao_peregrino.engines.providers import onnx_providers, session_options


def _center(box: list[int]) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2.0, y + h / 2.0


def _contains(outer: list[int], inner: list[int]) -> bool:
    cx, cy = _center(inner)
    x, y, w, h = outer
    return x <= cx <= x + w and y <= cy <= y + h


def fuse(texts: list[dict], icons: list[dict], min_h: int = 10) -> list[dict]:
    """Merge OCR boxes with detected UI icon boxes into button/icon/text elements."""
    used: set[int] = set()
    out: list[dict] = []
    for ic in icons:
        if ic["box"][3] < min_h:
            continue
        inside = [i for i, t in enumerate(texts) if _contains(ic["box"], t["box"])]
        if len(inside) > 2:
            continue
        used.update(inside)
        txt = " ".join(texts[i]["txt"] for i in inside)[:80]
        out.append(
            {
                "t": "button" if txt else "icon",
                "txt": txt,
                "box": ic["box"],
                "c": ic["c"],
            }
        )
    out.extend(
        {"t": "text", "txt": t["txt"], "box": t["box"], "c": t["c"]}
        for i, t in enumerate(texts)
        if i not in used
    )
    out.sort(key=lambda e: (e["box"][1], e["box"][0]))
    return out


class IconDetector:
    """YOLOv8n ONNX detector for clickable UI icons and elements (640x640)."""

    def __init__(self, path: Path) -> None:
        self.sess = ort.InferenceSession(
            str(path),
            sess_options=session_options(),
            providers=onnx_providers(),
        )
        inp = self.sess.get_inputs()[0]
        self.name = inp.name
        self.size = int(inp.shape[2])

    def run(self, img_bgr: np.ndarray, min_conf: float = 0.3, iou: float = 0.5) -> list[dict]:
        """Detect UI element bounding boxes [{box: [x,y,w,h], c}] in image coordinates."""
        h, w = img_bgr.shape[:2]
        r = min(self.size / w, self.size / h)
        nw, nh = round(w * r), round(h * r)
        dx, dy = (self.size - nw) // 2, (self.size - nh) // 2

        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[dy : dy + nh, dx : dx + nw] = cv2.resize(img_bgr, (nw, nh))
        x = (
            cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            .transpose(2, 0, 1)[None]
            .astype(np.float32)
            / 255.0
        )

        out = self.sess.run(None, {self.name: x})[0][0].T
        out = out[out[:, 4] >= min_conf]
        if not len(out):
            return []

        cx, cy, bw, bh, score = out.T
        boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), min_conf, iou)
        if len(keep) == 0:
            return []

        results: list[dict] = []
        for idx in np.array(keep).flatten():
            bx = max(0, int((boxes[idx][0] - dx) / r))
            by = max(0, int((boxes[idx][1] - dy) / r))
            bw_px = max(1, int(boxes[idx][2] / r))
            bh_px = max(1, int(boxes[idx][3] / r))
            results.append({"box": [bx, by, bw_px, bh_px], "c": round(float(score[idx]), 2)})
        return results
