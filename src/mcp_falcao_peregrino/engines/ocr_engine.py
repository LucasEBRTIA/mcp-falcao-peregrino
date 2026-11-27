"""RapidOCR engine wrapper with zoom super-resolution and noise filtering."""

from __future__ import annotations

import re

import cv2
import numpy as np
import onnxruntime as ort
from rapidocr_onnxruntime import RapidOCR

from mcp_falcao_peregrino.utils.stdio_guard import redirect_stdout_to_stderr

# Single isolated CJK ideograms are common RapidOCR false positives over icons.
_CJK_SOLO = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]$")


def quad_to_box(quad: list[list[float]]) -> list[int]:
    """Convert 4-point OCR polygon [[x, y], ...] into [x, y, w, h] integers."""
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    x, y = min(xs), min(ys)
    return [round(x), round(y), max(1, round(max(xs) - x)), max(1, round(max(ys) - y))]


def _iou(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def clean_texts(texts: list[dict]) -> list[dict]:
    """Remove isolated CJK icon hallucinations and high-overlap duplicate boxes."""
    out: list[dict] = []
    for item in texts:
        if _CJK_SOLO.match(item["txt"]):
            continue
        dup = next(
            (
                existing
                for existing in out
                if existing["txt"].casefold() == item["txt"].casefold()
                and _iou(existing["box"], item["box"]) > 0.8
            ),
            None,
        )
        if dup is not None:
            if item["c"] > dup["c"]:
                dup.update(item)
            continue
        out.append(dict(item))
    return out


def preprocess_for_zoom(
    img_bgr: np.ndarray,
    *,
    upscale: bool = True,
    enhance_contrast: bool = False,
) -> tuple[np.ndarray, float]:
    """Upscale small crops with Lanczos4 and optionally enhance contrast via CLAHE."""
    h, w = img_bgr.shape[:2]
    scale = 1.0
    out = img_bgr

    if upscale:
        min_dim = min(h, w)
        max_dim = max(h, w)
        if min_dim < 180:
            scale = 3.0
        elif min_dim < 480:
            scale = 2.0
        if max_dim * scale > 2048:
            scale = max(1.0, 2048.0 / max_dim)
        if scale > 1.05:
            new_w = max(1, round(w * scale))
            new_h = max(1, round(h * scale))
            out = cv2.resize(out, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            scale = 1.0

    if enhance_contrast:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_chan)
        out = cv2.cvtColor(cv2.merge([l_enhanced, a_chan, b_chan]), cv2.COLOR_LAB2BGR)

    return out, scale


class OcrEngine:
    """RapidOCR wrapper running on DirectML when available."""

    def __init__(self) -> None:
        dml = "DmlExecutionProvider" in ort.get_available_providers()
        with redirect_stdout_to_stderr():
            self._engine = RapidOCR(det_use_dml=dml, cls_use_dml=dml, rec_use_dml=dml)

    def run(
        self,
        img_bgr: np.ndarray,
        min_conf: float = 0.5,
        scale_back: float = 1.0,
    ) -> list[dict]:
        """Run OCR on BGR image and return cleaned [{txt, box, c}] in original coordinates."""
        with redirect_stdout_to_stderr():
            result, _ = self._engine(img_bgr)
        raw: list[dict] = []
        inv = 1.0 / scale_back if scale_back > 0 else 1.0
        for quad, txt, score in result or []:
            text = (txt or "").strip()
            conf = float(score)
            if not text or conf < min_conf:
                continue
            box = quad_to_box(quad)
            if inv != 1.0:
                box = [
                    round(box[0] * inv),
                    round(box[1] * inv),
                    max(1, round(box[2] * inv)),
                    max(1, round(box[3] * inv)),
                ]
            raw.append({"txt": text, "box": box, "c": round(conf, 2)})
        return clean_texts(raw)
