"""Visual pixel + element diff between a baseline image and a current image."""

from __future__ import annotations

import cv2
import numpy as np

from mcp_falcao_peregrino.models import VisualDiffRegion, VisualDiffResult, VisualElement


def _iou(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _moved(a: list[int], b: list[int], tol: int = 8) -> bool:
    return any(abs(x - y) > tol for x, y in zip(a, b))


def compare_images(
    baseline_bgr: np.ndarray,
    current_bgr: np.ndarray,
    baseline_elements: list[VisualElement],
    current_elements: list[VisualElement],
    *,
    baseline_id: str,
    current_id: str,
) -> VisualDiffResult:
    """Compute CIELAB perceptual delta-E map, changed pixel clusters, and element diff."""
    h, w = current_bgr.shape[:2]
    base_aligned = (
        cv2.resize(baseline_bgr, (w, h), interpolation=cv2.INTER_AREA)
        if baseline_bgr.shape[:2] != (h, w)
        else baseline_bgr
    )

    lab_a = cv2.cvtColor(base_aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_b = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    delta_e = np.sqrt(np.sum((lab_a - lab_b) ** 2, axis=2))

    mean_de = round(float(np.mean(delta_e)), 2)
    changed_mask = (delta_e > 12.0).astype(np.uint8) * 255
    changed_ratio = round(float(np.mean(delta_e > 12.0)), 4)

    kernel = np.ones((11, 11), np.uint8)
    clustered = cv2.morphologyEx(changed_mask, cv2.MORPH_CLOSE, kernel)
    clustered = cv2.dilate(clustered, kernel, iterations=1)
    contours, _ = cv2.findContours(clustered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total_area = float(max(1, w * h))
    regions: list[VisualDiffRegion] = []
    for cnt in contours:
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        if rw * rh < 64:
            continue
        regions.append(
            VisualDiffRegion(
                box=[int(rx), int(ry), int(rw), int(rh)],
                area_ratio=round((rw * rh) / total_area, 4),
            )
        )
    regions.sort(key=lambda r: -r.area_ratio)
    regions = regions[:15]

    matched_prev: set[int] = set()
    added: list[VisualElement] = []
    moved: list[dict[str, object]] = []

    for cur in current_elements:
        key = (cur.kind, cur.text.casefold())
        best_idx = None
        best_iou = 0.0
        for idx, prev in enumerate(baseline_elements):
            if idx in matched_prev or (prev.kind, prev.text.casefold()) != key:
                continue
            score = _iou(prev.box, cur.box)
            if score > best_iou or (best_idx is None and cur.text):
                best_idx, best_iou = idx, score
        if best_idx is None or (not cur.text and best_iou < 0.3):
            added.append(cur)
            continue
        matched_prev.add(best_idx)
        if _moved(baseline_elements[best_idx].box, cur.box):
            moved.append({"id": cur.id, "text": cur.text, "box": cur.box})

    removed = [
        prev.id for idx, prev in enumerate(baseline_elements) if idx not in matched_prev
    ]

    return VisualDiffResult(
        baseline_id=baseline_id,
        current_id=current_id,
        mean_delta_e=mean_de,
        changed_pixel_ratio=changed_ratio,
        changed_regions=regions,
        added_elements=added,
        removed_ids=removed,
        moved_elements=moved,
    )
