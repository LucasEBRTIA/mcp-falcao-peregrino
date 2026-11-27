"""Semantic hybrid SVG vectorizer combining vtracer (or OpenCV contours) with OCR <text> injection."""

from __future__ import annotations

import html
import re
from typing import Literal

import cv2
import numpy as np
import vtracer

from mcp_falcao_peregrino.models import SvgResult, VisualElement
from mcp_falcao_peregrino.vision.triage_and_colors import bgr_to_hex_and_name


def is_photo_too_complex(img_bgr: np.ndarray) -> tuple[bool, str]:
    """Reject realistic photographs or noisy textures that would blow up SVG token budgets."""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 256.0 / max(h, w))
    small = (
        cv2.resize(img_bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else img_bgr
    )

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    flat_ratio = float(np.mean(mag < 12.0))

    q = (small // 16).astype(np.uint16)
    packed = (q[:, :, 0] << 8) | (q[:, :, 1] << 4) | q[:, :, 2]
    _, counts = np.unique(packed, return_counts=True)
    probs = counts / float(packed.size)
    entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))

    if entropy > 5.8 and flat_ratio < 0.42:
        return (
            True,
            f"Região fotográfica/texturizada (entropia={entropy:.2f}, fundo_plano={flat_ratio:.2f}); "
            "vetorização SVG geraria tokens excessivos. Use get_scene_graph ou zoom_inspect.",
        )
    return False, ""


def mask_ocr_regions(img_bgr: np.ndarray, ocr_elements: list[VisualElement]) -> np.ndarray:
    """Fill OCR text bounding boxes with surrounding median background color before tracing."""
    masked = img_bgr.copy()
    h_img, w_img = masked.shape[:2]

    for el in ocr_elements:
        if not el.text.strip():
            continue
        x, y, w, h = el.box
        x1 = max(0, x - 2)
        y1 = max(0, y - 2)
        x2 = min(w_img, x + w + 2)
        y2 = min(h_img, y + h + 2)
        if x2 <= x1 or y2 <= y1:
            continue

        # Sample a 3px outer border ring around the text box for clean background fill.
        ox1 = max(0, x1 - 3)
        oy1 = max(0, y1 - 3)
        ox2 = min(w_img, x2 + 3)
        oy2 = min(h_img, y2 + 3)
        patch = masked[oy1:oy2, ox1:ox2]
        mask_border = np.ones(patch.shape[:2], dtype=bool)
        mask_border[(y1 - oy1) : (y2 - oy1), (x1 - ox1) : (x2 - ox1)] = False

        if np.any(mask_border):
            fill_bgr = np.median(patch[mask_border], axis=0).astype(np.uint8)
        else:
            fill_bgr = np.median(patch.reshape(-1, 3), axis=0).astype(np.uint8)
        masked[y1:y2, x1:x2] = fill_bgr

    return masked


def _contrast_text_hex(img_bgr: np.ndarray, box: list[int]) -> str:
    h_img, w_img = img_bgr.shape[:2]
    x, y, w, h = box
    x1 = max(0, min(w_img - 1, x))
    y1 = max(0, min(h_img - 1, y))
    x2 = max(x1 + 1, min(w_img, x + w))
    y2 = max(y1 + 1, min(h_img, y + h))
    patch = img_bgr[y1:y2, x1:x2]
    luma = float(np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)))
    return "#FFFFFF" if luma < 128.0 else "#111111"


def _build_text_nodes(img_bgr: np.ndarray, ocr_elements: list[VisualElement]) -> list[str]:
    nodes: list[str] = []
    for el in ocr_elements:
        txt = el.text.strip()
        if not txt:
            continue
        x, y, w, h = el.box
        font_size = max(10, round(h * 0.78))
        baseline_y = y + max(font_size, round(h * 0.82))
        fill = _contrast_text_hex(img_bgr, el.box)
        safe_txt = html.escape(txt)
        nodes.append(
            f'<text x="{x}" y="{baseline_y}" font-size="{font_size}" '
            f'font-family="sans-serif" fill="{fill}">{safe_txt}</text>'
        )
    return nodes


def _vectorize_contours(masked_bgr: np.ndarray, w: int, h: int, k: int = 8) -> str:
    """Fallback/geometric OpenCV contour vectorizer producing clean <polygon> paths."""
    pixels = masked_bgr.reshape(-1, 3)
    quant = (pixels // 16) * 16 + 8
    uniq, counts = np.unique(quant, axis=0, return_counts=True)

    if len(uniq) <= k:
        centers = uniq.astype(np.uint8)
        labels = np.zeros(len(pixels), dtype=np.int32)
        for idx, c in enumerate(centers):
            labels[np.all(quant == c, axis=1)] = idx
    else:
        sample = pixels.astype(np.float32)
        if len(sample) > 6000:
            sample = sample[:: max(1, len(sample) // 6000)]
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, _, fcenters = cv2.kmeans(sample, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
        centers = np.clip(np.round(fcenters), 0, 255).astype(np.uint8)
        dists = np.linalg.norm(pixels[:, None, :].astype(np.float32) - centers[None, :, :].astype(np.float32), axis=2)
        labels = np.argmin(dists, axis=1)

    label_img = labels.reshape(h, w)
    # Identify dominant background cluster (skip drawing full-canvas rect by setting SVG background or first rect)
    bg_idx = int(np.bincount(labels).argmax())
    bg_b, bg_g, bg_r = (int(v) for v in centers[bg_idx])
    bg_hex, _ = bgr_to_hex_and_name(bg_b, bg_g, bg_r)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'<rect width="{w}" height="{h}" fill="{bg_hex}"/>',
    ]

    for idx, center in enumerate(centers):
        if idx == bg_idx:
            continue
        mask = (label_img == idx).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        b, g, r = (int(v) for v in center)
        fill_hex, _ = bgr_to_hex_and_name(b, g, r)
        for cnt in contours:
            if cv2.contourArea(cnt) < 25.0:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, max(1.5, 0.015 * peri), True)
            if len(approx) < 3:
                continue
            pts = " ".join(f"{int(p[0][0])},{int(p[0][1])}" for p in approx)
            parts.append(f'<polygon points="{pts}" fill="{fill_hex}"/>')

    parts.append("</svg>")
    return "\n".join(parts)


def _normalize_vtracer_svg(raw_svg: str, w: int, h: int) -> str:
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", raw_svg).strip()
    if "viewBox=" not in svg:
        svg = svg.replace("<svg ", f'<svg viewBox="0 0 {w} {h}" ', 1)
    # Compact consecutive whitespace
    svg = re.sub(r"\n\s*", "\n", svg)
    return svg


def _inject_text_and_trim(
    svg: str,
    text_nodes: list[str],
    max_tokens: int,
) -> tuple[str, int, bool]:
    if text_nodes:
        joined_texts = "\n".join(text_nodes)
        svg = svg.replace("</svg>", f"{joined_texts}\n</svg>") if "</svg>" in svg else f"{svg}\n{joined_texts}"

    est = max(1, len(svg) // 4)
    if est <= max_tokens:
        return svg, est, False

    # Trim lowest-impact path/polygon elements from the end while preserving <text> and <svg> wrapper.
    lines = svg.splitlines()
    shape_indices = [
        i for i, ln in enumerate(lines) if ln.lstrip().startswith(("<path ", "<polygon "))
    ]
    char_budget = max(200, max_tokens * 4)
    current_len = len(svg)
    drop: set[int] = set()
    for idx in reversed(shape_indices):
        if current_len <= char_budget:
            break
        drop.add(idx)
        current_len -= len(lines[idx]) + 1

    trimmed = "\n".join(ln for i, ln in enumerate(lines) if i not in drop)
    return trimmed, max(1, len(trimmed) // 4), True


def vectorize_image(
    img_bgr: np.ndarray,
    ocr_elements: list[VisualElement],
    *,
    max_tokens: int = 1500,
    mode: Literal["vtracer", "contours", "auto"] = "vtracer",
) -> SvgResult:
    """Convert non-photographic icon/diagram/UI crop into clean semantic SVG + OCR <text>."""
    h, w = img_bgr.shape[:2]
    too_complex, reason = is_photo_too_complex(img_bgr)
    if too_complex:
        return SvgResult(
            image_id="",
            region=[0, 0, w, h],
            mode="rejected",
            rejected=True,
            reason=reason,
        )

    masked = mask_ocr_regions(img_bgr, ocr_elements)
    text_nodes = _build_text_nodes(img_bgr, ocr_elements)

    used_mode: Literal["vtracer", "contours"] = "contours" if mode == "contours" else "vtracer"
    if used_mode == "contours":
        raw_svg = _vectorize_contours(masked, w, h)
    else:
        ok, png_buf = cv2.imencode(".png", masked)
        if not ok:
            raise ValueError("Falha ao codificar PNG temporário para vetorização.")
        png_bytes = png_buf.tobytes()
        raw_svg = _normalize_vtracer_svg(
            vtracer.convert_raw_image_to_svg(
                png_bytes,
                img_format="png",
                colormode="color",
                hierarchical="stacked",
                mode="polygon",
                filter_speckle=8,
                color_precision=5,
                layer_difference=24,
                corner_threshold=60,
                length_threshold=4.0,
                path_precision=1,
            ),
            w,
            h,
        )
        if len(raw_svg) // 4 > max_tokens:
            raw_svg = _normalize_vtracer_svg(
                vtracer.convert_raw_image_to_svg(
                    png_bytes,
                    img_format="png",
                    colormode="color",
                    hierarchical="stacked",
                    mode="polygon",
                    filter_speckle=24,
                    color_precision=4,
                    layer_difference=42,
                    corner_threshold=60,
                    length_threshold=6.0,
                    path_precision=0,
                ),
                w,
                h,
            )

    final_svg, est_tokens, truncated = _inject_text_and_trim(raw_svg, text_nodes, max_tokens)
    return SvgResult(
        image_id="",
        region=[0, 0, w, h],
        mode=used_mode,
        rejected=False,
        estimated_tokens=est_tokens,
        truncated=truncated,
        svg=final_svg,
    )
