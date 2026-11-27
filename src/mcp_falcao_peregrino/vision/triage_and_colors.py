"""Fast (< 10 ms) deterministic image archetype triage and CIELAB hex palette extraction."""

from __future__ import annotations

import cv2
import numpy as np

from mcp_falcao_peregrino.models import ColorSwatch, TriageResult

# Semantic Portuguese reference palette (sRGB tuples converted once to CIELAB).
_SEMANTIC_SRGB: list[tuple[str, tuple[int, int, int]]] = [
    ("preto", (18, 18, 22)),
    ("branco", (245, 245, 248)),
    ("cinza-claro", (200, 204, 210)),
    ("cinza", (128, 132, 140)),
    ("cinza-escuro", (58, 62, 70)),
    ("vermelho", (220, 48, 48)),
    ("vermelho-escuro", (135, 24, 30)),
    ("laranja", (235, 128, 36)),
    ("amarelo", (238, 204, 48)),
    ("verde", (46, 178, 86)),
    ("verde-escuro", (24, 102, 52)),
    ("ciano", (38, 188, 204)),
    ("azul-claro", (105, 180, 245)),
    ("azul", (35, 85, 225)),
    ("azul-escuro", (20, 42, 128)),
    ("roxo", (138, 43, 195)),
    ("rosa", (226, 94, 158)),
    ("marrom", (122, 74, 44)),
    ("bege", (224, 206, 174)),
]


def _srgb_to_lab(rgb: tuple[int, int, int]) -> np.ndarray:
    px = np.uint8([[[rgb[2], rgb[1], rgb[0]]]])
    return cv2.cvtColor(px, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


_REF_LAB: list[tuple[str, np.ndarray]] = [
    (name, _srgb_to_lab(rgb)) for name, rgb in _SEMANTIC_SRGB
]


def bgr_to_hex_and_name(b: int, g: int, r: int) -> tuple[str, str]:
    """Convert BGR uint8 values into exact #RRGGBB hex and closest CIELAB semantic color name."""
    ri, gi, bi = int(np.clip(r, 0, 255)), int(np.clip(g, 0, 255)), int(np.clip(b, 0, 255))
    hex_code = f"#{ri:02X}{gi:02X}{bi:02X}"
    lab = _srgb_to_lab((ri, gi, bi))
    best_name = min(_REF_LAB, key=lambda item: float(np.linalg.norm(lab - item[1])))[0]
    return hex_code, best_name


def extract_palette(img_bgr: np.ndarray, k: int = 5) -> list[ColorSwatch]:
    """Extract top k dominant colors with real #RRGGBB hex codes and coverage ratios."""
    if img_bgr.size == 0:
        return []
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 160.0 / max(h, w))
    small = (
        cv2.resize(
            img_bgr,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_NEAREST,
        )
        if scale < 1.0
        else img_bgr
    )
    pixels = small.reshape(-1, 3)

    # Fast exact path when image has few distinct quantized colors (UI/logos/diagrams).
    quant = (pixels // 8) * 8 + 4
    uniq, counts = np.unique(quant, axis=0, return_counts=True)
    total = float(len(pixels))

    if len(uniq) <= max(k, 8):
        order = np.argsort(-counts)[:k]
        swatches: list[ColorSwatch] = []
        for idx in order:
            mask = np.all(quant == uniq[idx], axis=1)
            mean_bgr = pixels[mask].mean(axis=0)
            hex_code, name = bgr_to_hex_and_name(round(mean_bgr[0]), round(mean_bgr[1]), round(mean_bgr[2]))
            swatches.append(ColorSwatch(hex=hex_code, name=name, ratio=round(float(counts[idx] / total), 3)))
        return swatches

    sample = pixels.astype(np.float32)
    if len(sample) > 8000:
        step = max(1, len(sample) // 8000)
        sample = sample[::step]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, labels, centers = cv2.kmeans(sample, min(k, len(sample)), None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    label_ids, label_counts = np.unique(labels.flatten(), return_counts=True)
    sample_total = float(len(sample))
    order = np.argsort(-label_counts)
    out: list[ColorSwatch] = []
    for idx in order:
        cid = int(label_ids[idx])
        b, g, r = centers[cid]
        hex_code, name = bgr_to_hex_and_name(round(b), round(g), round(r))
        out.append(ColorSwatch(hex=hex_code, name=name, ratio=round(float(label_counts[idx] / sample_total), 3)))
    return out


def dominant_box_color(img_bgr: np.ndarray, box: list[int]) -> ColorSwatch:
    """Return dominant real #RRGGBB color inside a bounding box (sampling inner core to avoid borders)."""
    h_img, w_img = img_bgr.shape[:2]
    x, y, w, h = box
    x1 = max(0, min(w_img - 1, x))
    y1 = max(0, min(h_img - 1, y))
    x2 = max(x1 + 1, min(w_img, x + w))
    y2 = max(y1 + 1, min(h_img, y + h))

    # Sample inner 60% when box is large enough so exterior background padding doesn't bias color.
    if (x2 - x1) >= 12 and (y2 - y1) >= 12:
        dx = (x2 - x1) // 5
        dy = (y2 - y1) // 5
        crop = img_bgr[y1 + dy : y2 - dy, x1 + dx : x2 - dx]
    else:
        crop = img_bgr[y1:y2, x1:x2]

    palette = extract_palette(crop, k=1)
    if not palette:
        return ColorSwatch(hex="#000000", name="preto", ratio=1.0)
    return palette[0]


def classify_archetype(img_bgr: np.ndarray) -> TriageResult:
    """Classify image archetype and extract quality metrics + hex palette in < 10 ms."""
    h_orig, w_orig = img_bgr.shape[:2]
    scale = min(1.0, 320.0 / max(h_orig, w_orig))
    small = (
        cv2.resize(img_bgr, (max(1, round(w_orig * scale)), max(1, round(h_orig * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else img_bgr
    )

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    flat_ratio = float(np.mean(mag < 12.0))

    strong = mag >= 28.0
    strong_count = int(np.sum(strong))
    if strong_count > 0:
        agx = np.abs(gx[strong])
        agy = np.abs(gy[strong])
        axis_aligned = np.sum((agx > 3.0 * agy) | (agy > 3.0 * agx))
        edge_hv_ratio = float(axis_aligned / strong_count)
    else:
        edge_hv_ratio = 0.0

    # 4-bit-per-channel color entropy (max 12 bits)
    q = (small // 16).astype(np.uint16)
    packed = (q[:, :, 0] << 8) | (q[:, :, 1] << 4) | q[:, :, 2]
    _, counts = np.unique(packed, return_counts=True)
    probs = counts / float(packed.size)
    color_entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))
    unique_q_colors = len(counts)

    if flat_ratio >= 0.62 and color_entropy <= 3.6 and (
        max(h_orig, w_orig) <= 720 or (edge_hv_ratio < 0.72 and unique_q_colors <= 28)
    ):
        archetype = "diagram_or_icon"
        recommended = ["vectorize_region", "get_spatial_map", "zoom_inspect"]
    elif flat_ratio >= 0.58 and edge_hv_ratio >= 0.50 and color_entropy <= 5.0:
        if max(h_orig, w_orig) >= 720 and unique_q_colors <= 40 and color_entropy >= 1.8:
            archetype = "ui_screenshot"
            recommended = ["get_spatial_map", "zoom_inspect"]
        else:
            archetype = "chart_or_table"
            recommended = ["get_spatial_map", "zoom_inspect"]
    elif flat_ratio >= 0.48 and edge_hv_ratio >= 0.42 and color_entropy <= 5.4:
        archetype = "ui_screenshot"
        recommended = ["get_spatial_map", "zoom_inspect", "ask_visual"]
    else:
        archetype = "photo_scene"
        recommended = ["get_scene_graph", "ask_visual", "zoom_inspect"]

    palette = extract_palette(small, k=5)

    return TriageResult(
        archetype=archetype,
        width=w_orig,
        height=h_orig,
        sharpness=round(sharpness, 1),
        contrast=round(contrast, 1),
        edge_hv_ratio=round(edge_hv_ratio, 3),
        color_entropy=round(color_entropy, 2),
        palette=palette,
        recommended_tools=recommended,
    )
