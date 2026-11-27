"""Structured JSON Scene Graph builder combining grounded objects, OWLv2, OCR, and CIELAB colors."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from mcp_falcao_peregrino.models import (
    SceneEntity,
    SceneGraphResult,
    SceneRelation,
    VisualElement,
)
from mcp_falcao_peregrino.vision.triage_and_colors import dominant_box_color


def zone_name(box: list[int], img_w: int, img_h: int) -> str:
    """Map box center into a readable 3x3 Portuguese spatial zone."""
    x, y, w, h = box
    cx = (x + w / 2.0) / max(1, img_w)
    cy = (y + h / 2.0) / max(1, img_h)

    col = 0 if cx < 0.33 else (1 if cx < 0.67 else 2)
    row = 0 if cy < 0.33 else (1 if cy < 0.67 else 2)

    grid = {
        (0, 0): "canto superior esquerdo",
        (0, 1): "topo centro",
        (0, 2): "canto superior direito",
        (1, 0): "meio esquerda",
        (1, 1): "centro",
        (1, 2): "meio direita",
        (2, 0): "canto inferior esquerdo",
        (2, 1): "base centro",
        (2, 2): "canto inferior direito",
    }
    return grid[(row, col)]


def depth_hint(box: list[int], img_w: int, img_h: int) -> Literal["primeiro_plano", "plano_medio", "fundo"]:
    """Estimate coarse depth layer from normalized box area and vertical placement."""
    _, y, w, h = box
    area_ratio = (w * h) / float(max(1, img_w * img_h))
    bottom_ratio = (y + h) / float(max(1, img_h))
    if area_ratio >= 0.14 or bottom_ratio >= 0.78:
        return "primeiro_plano"
    if area_ratio >= 0.035 or bottom_ratio >= 0.45:
        return "plano_medio"
    return "fundo"


def _iou(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _contains_center(outer: list[int], inner: list[int]) -> bool:
    ix, iy, iw, ih = inner
    cx, cy = ix + iw / 2.0, iy + ih / 2.0
    ox, oy, ow, oh = outer
    return ox <= cx <= ox + ow and oy <= cy <= oy + oh


def infer_relations(
    entities: list[SceneEntity],
    ocr_texts: list[VisualElement],
    img_w: int,
    img_h: int,
) -> list[SceneRelation]:
    """Infer explicit geometric spatial relations between entities and OCR labels."""
    relations: list[SceneRelation] = []
    max_dim = max(1, img_w, img_h)

    for i, a in enumerate(entities):
        ax, ay, aw, ah = a.box
        a_area = aw * ah
        for j, b in enumerate(entities):
            if i == j:
                continue
            bx, by, bw, bh = b.box
            b_area = bw * bh

            if _contains_center(b.box, a.box) and a_area < 0.78 * b_area:
                relations.append(
                    SceneRelation(subject_id=a.id, predicate="inside", object_id=b.id, object_label=b.label)
                )
                continue

            if _iou(a.box, b.box) > 0.2:
                if i < j:
                    relations.append(
                        SceneRelation(
                            subject_id=a.id, predicate="overlapping", object_id=b.id, object_label=b.label
                        )
                    )
                continue

            horiz_overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx))
            min_w = max(1, min(aw, bw))
            if horiz_overlap / min_w >= 0.3:
                v_gap = by - (ay + ah)
                if -0.18 * bh <= v_gap <= max(20, 0.22 * max_dim):
                    relations.append(
                        SceneRelation(
                            subject_id=a.id, predicate="on_top_of", object_id=b.id, object_label=b.label
                        )
                    )
                    continue
                if ay > by + bh and (ay - (by + bh)) <= 0.25 * max_dim:
                    relations.append(
                        SceneRelation(subject_id=a.id, predicate="below", object_id=b.id, object_label=b.label)
                    )
                    continue

            vert_overlap = max(0, min(ay + ah, by + bh) - max(ay, by))
            min_h = max(1, min(ah, bh))
            if vert_overlap / min_h >= 0.3:
                if (ax + aw) <= bx and (bx - (ax + aw)) <= 0.28 * max_dim:
                    relations.append(
                        SceneRelation(
                            subject_id=a.id, predicate="left_of", object_id=b.id, object_label=b.label
                        )
                    )
                elif (bx + bw) <= ax and (ax - (bx + bw)) <= 0.28 * max_dim:
                    relations.append(
                        SceneRelation(
                            subject_id=a.id, predicate="right_of", object_id=b.id, object_label=b.label
                        )
                    )

        for ocr in ocr_texts:
            if _contains_center(a.box, ocr.box):
                relations.append(
                    SceneRelation(
                        subject_id=a.id,
                        predicate="contains_text",
                        object_id=ocr.id,
                        object_label=ocr.text,
                    )
                )

    return relations


def _norm_label(label: str) -> str:
    low = " ".join(label.casefold().split())
    for art in ("the ", "a ", "an "):
        if low.startswith(art):
            return low[len(art) :].strip()
    return low


def _dedupe_raw_entities(raw_entities: list[dict]) -> list[dict]:
    """Merge near-identical overlapping boxes (e.g., 'A woman' and 'The woman') before graph inference."""
    kept: list[dict] = []
    for item in raw_entities:
        box = item["box"]
        eng = item.get("engine", "florence")
        norm = _norm_label(item["label"])
        conf = float(item.get("c", 0.7))

        dup_idx: int | None = None
        for idx, prev in enumerate(kept):
            iou = _iou(prev["box"], box)
            same_engine_dup = prev.get("engine", "florence") == eng and iou > 0.85
            same_label_dup = _norm_label(prev["label"]) == norm and iou > 0.75
            if same_engine_dup or same_label_dup:
                dup_idx = idx
                break

        if dup_idx is None:
            kept.append(item)
        else:
            prev_conf = float(kept[dup_idx].get("c", 0.7))
            if conf > prev_conf:
                kept[dup_idx] = item
    return kept


def build_scene_graph(
    img_bgr,
    *,
    image_id: str,
    region: list[int],
    summary: str,
    raw_entities: list[dict],
    ocr_texts: list[VisualElement],
) -> SceneGraphResult:
    """Assemble enriched SceneGraphResult from grounded/OWLv2 detections and OCR."""
    h_img, w_img = img_bgr.shape[:2]
    deduped = _dedupe_raw_entities(raw_entities)
    entities: list[SceneEntity] = []
    counts: Counter[str] = Counter()

    for idx, item in enumerate(deduped, 1):
        box = item["box"]
        label = item["label"]
        swatch = dominant_box_color(img_bgr, box)
        eid = item.get("id") or f"g{idx}"
        counts[label] += 1
        entities.append(
            SceneEntity(
                id=eid,
                label=label,
                box=box,
                confidence=float(item.get("c", 0.7)),
                zone=zone_name(box, w_img, h_img),
                depth_hint=depth_hint(box, w_img, h_img),
                color_hex=swatch.hex,
                color_name=swatch.name,
                source_engine=item.get("engine", "florence"),
            )
        )

    relations = infer_relations(entities, ocr_texts, w_img, h_img)
    return SceneGraphResult(
        image_id=image_id,
        region=region,
        summary=summary,
        counts=dict(counts),
        entities=entities,
        relations=relations,
        ocr_texts=ocr_texts,
    )
