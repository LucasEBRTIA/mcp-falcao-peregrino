"""Florence-2-base-ft ONNX engine with cached vision encoder, grounding, region caption, and VQA."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from mcp_falcao_peregrino.engines.providers import onnx_providers, session_options

START = EOS = 2
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255.0
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255.0

_LOC_BOX_RE = re.compile(r"([^<]*?)<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>")


_SPECIAL_TAGS_RE = re.compile(r"</?(?:s|pad|unk|od|ocr|cap|ncap|dcap|grounding|seg|sep)>")


def _clean_label(raw: str) -> str:
    return _SPECIAL_TAGS_RE.sub("", raw).strip(" ,.;:")


def parse_loc_boxes(raw_text: str, img_w: int, img_h: int) -> list[dict]:
    """Parse Florence-2 <loc_x1><loc_y1><loc_x2><loc_y2> spans into pixel [x, y, w, h] dicts."""
    cleaned_raw = _SPECIAL_TAGS_RE.sub("", raw_text)
    found: list[dict] = []
    last_label = "object"
    for match in _LOC_BOX_RE.finditer(cleaned_raw):
        label = _clean_label(match.group(1))
        if label:
            last_label = label
        else:
            label = last_label

        x1 = int(match.group(2)) / 999.0 * img_w
        y1 = int(match.group(3)) / 999.0 * img_h
        x2 = int(match.group(4)) / 999.0 * img_w
        y2 = int(match.group(5)) / 999.0 * img_h

        rx1 = max(0, min(img_w - 1, round(min(x1, x2))))
        ry1 = max(0, min(img_h - 1, round(min(y1, y2))))
        rx2 = max(rx1 + 1, min(img_w, round(max(x1, x2))))
        ry2 = max(ry1 + 1, min(img_h, round(max(y1, y2))))
        found.append(
            {
                "label": label,
                "box": [rx1, ry1, rx2 - rx1, ry2 - ry1],
                "c": 0.75,
            }
        )
    return found


def box_to_loc_tokens(box: list[int], img_w: int, img_h: int) -> str:
    """Convert pixel [x, y, w, h] into Florence-2 <loc_x1><loc_y1><loc_x2><loc_y2> tokens."""
    x, y, w, h = box
    x1 = max(0, min(999, round(x / max(1, img_w) * 999)))
    y1 = max(0, min(999, round(y / max(1, img_h) * 999)))
    x2 = max(x1, min(999, round((x + w) / max(1, img_w) * 999)))
    y2 = max(y1, min(999, round((y + h) / max(1, img_h) * 999)))
    return f"<loc_{x1}><loc_{y1}><loc_{x2}><loc_{y2}>"


def _banned_next_tokens(generated: list[int], ngram_size: int) -> set[int]:
    if ngram_size <= 1 or len(generated) < ngram_size - 1:
        return set()
    prefix = tuple(generated[-(ngram_size - 1) :])
    banned: set[int] = set()
    limit = len(generated) - ngram_size + 1
    for idx in range(limit):
        if tuple(generated[idx : idx + ngram_size - 1]) == prefix:
            banned.add(generated[idx + ngram_size - 1])
    return banned


class FlorenceEngine:
    """Multi-task Florence-2-base-ft ONNX engine with reusable visual embeddings."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.tok = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        opts = session_options()
        provs = onnx_providers()

        def load(name: str) -> ort.InferenceSession:
            return ort.InferenceSession(
                str(self.folder / "onnx" / name),
                sess_options=opts,
                providers=provs,
            )

        self.vision = load("vision_encoder.onnx")
        self.embed = load("embed_tokens.onnx")
        self.encoder = load("encoder_model.onnx")
        self.decoder = load("decoder_model.onnx")
        self.vision_input = self.vision.get_inputs()[0].name
        self.embed_input = self.embed.get_inputs()[0].name

    def _pixels(self, img_bgr: np.ndarray) -> np.ndarray:
        x = cv2.resize(img_bgr, (768, 768), interpolation=cv2.INTER_AREA)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32)
        return ((x - MEAN) / STD).transpose(2, 0, 1)[None]

    def encode_image(self, img_bgr: np.ndarray) -> np.ndarray:
        """Run vision_encoder once to produce cacheable (1, 577, 768) embeddings."""
        return self.vision.run(None, {self.vision_input: self._pixels(img_bgr)})[0]

    def run_task(
        self,
        vis_embeds: np.ndarray,
        prompt_text: str,
        *,
        max_new: int = 96,
        no_repeat_ngram_size: int = 3,
        skip_special_tokens: bool = False,
    ) -> str:
        """Execute any Florence-2 natural-language task prompt using cached visual embeddings."""
        ids = np.array([self.tok.encode(prompt_text).ids], np.int64)
        text = self.embed.run(None, {self.embed_input: ids})[0]
        emb = np.concatenate([vis_embeds, text], axis=1).astype(np.float32)
        mask = np.ones(emb.shape[:2], np.int64)
        enc = self.encoder.run(None, {"inputs_embeds": emb, "attention_mask": mask})[0]

        out = [START]
        for _ in range(max_new):
            de = self.embed.run(None, {self.embed_input: np.array([out], np.int64)})[0]
            logits = self.decoder.run(
                None,
                {
                    "inputs_embeds": de,
                    "encoder_hidden_states": enc,
                    "encoder_attention_mask": mask,
                },
            )[0][0, -1].copy()

            for bad_id in _banned_next_tokens(out, no_repeat_ngram_size):
                if 0 <= bad_id < logits.shape[0]:
                    logits[bad_id] = -1e9

            nxt = int(logits.argmax())
            if nxt == EOS:
                break
            out.append(nxt)

        return self.tok.decode(out[1:], skip_special_tokens=skip_special_tokens).strip()

    def caption(self, vis_embeds: np.ndarray, detail: str = "more") -> str:
        prompts = {
            "short": "What does the image describe?",
            "detailed": "Describe in detail what is shown in the image.",
            "more": "Describe with a paragraph what is shown in the image.",
        }
        prompt = prompts.get(detail, prompts["more"])
        return self.run_task(vis_embeds, prompt, max_new=96, skip_special_tokens=True)

    def phrase_grounding(
        self,
        vis_embeds: np.ndarray,
        caption_or_phrases: str,
        img_size: tuple[int, int],
    ) -> list[dict]:
        prompt = f"Locate the phrases in the caption: {caption_or_phrases}"
        raw = self.run_task(vis_embeds, prompt, max_new=112, skip_special_tokens=False)
        return parse_loc_boxes(raw, img_size[0], img_size[1])

    def dense_regions(self, vis_embeds: np.ndarray, img_size: tuple[int, int]) -> list[dict]:
        raw = self.run_task(
            vis_embeds,
            "Locate the objects in the image, with their descriptions.",
            max_new=112,
            skip_special_tokens=False,
        )
        return parse_loc_boxes(raw, img_size[0], img_size[1])

    def describe_region(
        self,
        vis_embeds: np.ndarray,
        box: list[int],
        img_size: tuple[int, int],
    ) -> str:
        loc = box_to_loc_tokens(box, img_size[0], img_size[1])
        return self.run_task(
            vis_embeds,
            f"What does the region {loc} describe?",
            max_new=64,
            skip_special_tokens=True,
        )

    def vqa(self, vis_embeds: np.ndarray, question_en: str) -> str:
        return self.run_task(vis_embeds, question_en.strip(), max_new=64, skip_special_tokens=True)
