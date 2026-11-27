"""Open-vocabulary object detector (OWLv2 ONNX) for zero-shot counting and verification."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from mcp_falcao_peregrino.engines.providers import onnx_providers, session_options

SIZE = 960
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32) * 255.0
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32) * 255.0


class OwlEngine:
    """OWLv2 zero-shot detector returning boxes and per-label counts."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.tok = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        self.sess = ort.InferenceSession(
            str(self.folder / "onnx" / "model.onnx"),
            sess_options=session_options(),
            providers=onnx_providers(),
        )

    def detect(
        self,
        img_bgr: np.ndarray,
        prompts: list[str],
        min_conf: float = 0.14,
        iou: float = 0.45,
        max_area: float = 0.45,
    ) -> list[dict]:
        """Run OWLv2 on img_bgr for a list of English object prompts."""
        clean_prompts = [p.strip() for p in prompts if p and p.strip()]
        if not clean_prompts:
            return []

        h, w = img_bgr.shape[:2]
        enc = [self.tok.encode(p).ids for p in clean_prompts]
        n = max(len(e) for e in enc)
        ids = np.array([e + [0] * (n - len(e)) for e in enc], np.int64)
        mask = np.array([[1] * len(e) + [0] * (n - len(e)) for e in enc], np.int64)

        x = cv2.resize(img_bgr, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]

        logits, boxes = self.sess.run(
            ["logits", "pred_boxes"],
            {"pixel_values": x, "input_ids": ids, "attention_mask": mask},
        )
        scores = 1.0 / (1.0 + np.exp(-logits[0]))

        found: list[dict] = []
        for qi, label in enumerate(clean_prompts):
            sc = scores[:, qi]
            rects: list[list[float]] = []
            confs: list[float] = []
            for idx in np.where(sc >= min_conf)[0]:
                cx, cy, bw, bh = boxes[0, idx]
                if bw * bh > max_area:
                    continue
                rects.append(
                    [
                        float((cx - bw / 2.0) * w),
                        float((cy - bh / 2.0) * h),
                        float(bw * w),
                        float(bh * h),
                    ]
                )
                confs.append(float(sc[idx]))
            if not rects:
                continue
            keep = np.array(cv2.dnn.NMSBoxes(rects, confs, min_conf, iou)).reshape(-1)
            for k in keep:
                x1, y1, bw_px, bh_px = rects[k]
                rx = max(0, round(x1))
                ry = max(0, round(y1))
                rw = max(1, min(w - rx, round(bw_px)))
                rh = max(1, min(h - ry, round(bh_px)))
                found.append(
                    {
                        "t": "object",
                        "txt": label,
                        "c": round(confs[k], 2),
                        "box": [rx, ry, rw, rh],
                    }
                )
        found.sort(key=lambda e: -e["c"])
        return found
