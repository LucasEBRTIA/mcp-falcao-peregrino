"""VisionRouter: orchestrates 2-pass active vision across ONNX engines and deterministic pipelines."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np

from mcp_falcao_peregrino.config import FalcaoSettings, resolve_models_dir
from mcp_falcao_peregrino.engines.ocr_engine import preprocess_for_zoom
from mcp_falcao_peregrino.engines.providers import ModelHub
from mcp_falcao_peregrino.engines.ui_detector import fuse
from mcp_falcao_peregrino.models import (
    ImageInspection,
    SceneGraphResult,
    SpatialMapResult,
    SvgResult,
    VisualAnswer,
    VisualElement,
    ZoomResult,
)
from mcp_falcao_peregrino.vision.diff_visual import compare_images
from mcp_falcao_peregrino.vision.loader import (
    CachedImage,
    ImageSessionStore,
    load_image,
    resolve_region,
)
from mcp_falcao_peregrino.vision.scene_graph import build_scene_graph
from mcp_falcao_peregrino.vision.spatial_map import build_spatial_map
from mcp_falcao_peregrino.vision.triage_and_colors import (
    classify_archetype,
    dominant_box_color,
    extract_palette,
)
from mcp_falcao_peregrino.vision.vectorizer import vectorize_image


def _shift_elements(elements: list[VisualElement], dx: int, dy: int) -> list[VisualElement]:
    if dx == 0 and dy == 0:
        return elements
    shifted: list[VisualElement] = []
    for el in elements:
        x, y, w, h = el.box
        shifted.append(el.model_copy(update={"box": [x + dx, y + dy, w, h]}))
    return shifted


def _format_compact(
    image_id: str,
    width: int,
    height: int,
    archetype: str,
    summary: str,
    elements: list[VisualElement],
    truncated: int = 0,
) -> str:
    head = f"#{image_id} {width}x{height} {archetype}"
    if truncated:
        head += f" trunc={truncated}"
    lines = [head, f"summary: {summary}"]
    for el in elements:
        box = ",".join(str(v) for v in el.box)
        color_part = f" {el.color_hex}" if el.color_hex else ""
        lines.append(f'{el.id} {el.kind} "{el.text}" {box} {el.confidence:.2f}{color_part}')
    return "\n".join(lines)


class VisionRouter:
    """Stateful orchestrator managing image LRU cache, Florence embeddings, and 6 vision operations."""

    def __init__(self, settings: FalcaoSettings | None = None) -> None:
        self.settings = settings or FalcaoSettings()
        self.models_dir = resolve_models_dir(self.settings)
        self.hub = ModelHub(self.models_dir, idle_unload_seconds=self.settings.idle_unload_seconds)
        self.store = ImageSessionStore(max_items=self.settings.max_cached_images)

    def _get_florence_vis(self, entry: CachedImage, crop_key: str, img_bgr: np.ndarray) -> np.ndarray | None:
        if crop_key in entry.florence_vis_cache:
            return entry.florence_vis_cache[crop_key]
        florence = self.hub.get_florence()
        if florence is None:
            return None
        vis = florence.encode_image(img_bgr)
        entry.florence_vis_cache[crop_key] = vis
        return vis

    def _extract_ocr_and_ui(
        self,
        img_bgr: np.ndarray,
        *,
        with_icons: bool = True,
        min_conf: float | None = None,
        annotate_colors: bool = True,
        id_prefix: str = "e",
    ) -> list[VisualElement]:
        conf = self.settings.default_ocr_min_conf if min_conf is None else min_conf
        ocr = self.hub.get_ocr()
        texts = ocr.run(img_bgr, min_conf=conf)
        ui = self.hub.get_ui_detector() if with_icons else None
        icons = ui.run(img_bgr, min_conf=0.3) if ui is not None else []
        fused = fuse(texts, icons)

        elements: list[VisualElement] = []
        for idx, item in enumerate(fused, 1):
            c_hex = None
            c_name = None
            if annotate_colors and (item["t"] in ("button", "icon") or idx <= 25):
                sw = dominant_box_color(img_bgr, item["box"])
                c_hex, c_name = sw.hex, sw.name
            elements.append(
                VisualElement(
                    id=f"{id_prefix}{idx}",
                    kind=item["t"],
                    text=item["txt"],
                    box=item["box"],
                    confidence=float(item["c"]),
                    color_hex=c_hex,
                    color_name=c_name,
                )
            )
        return elements

    def inspect_image(
        self,
        source: str,
        *,
        mode: Literal["auto", "ocr", "caption", "full"] = "auto",
        compare_to: str | None = None,
        max_elements: int = 60,
    ) -> ImageInspection:
        """Pass 1 X-Ray: fast triage, palette, OCR/UI or Florence caption+grounding, optional visual diff."""
        t0 = time.perf_counter()
        entry = load_image(source, self.store, self.settings)
        triage = entry.triage or classify_archetype(entry.img_bgr)
        entry.triage = triage

        run_ocr = mode in ("auto", "ocr", "full")
        run_florence = mode in ("caption", "full") or (
            mode == "auto" and triage.archetype == "photo_scene"
        )

        elements: list[VisualElement] = []
        if run_ocr:
            with_icons = triage.archetype in ("ui_screenshot", "chart_or_table", "diagram_or_icon") or mode == "full"
            elements = self._extract_ocr_and_ui(entry.img_bgr, with_icons=with_icons)
            entry.elements = elements

        scene_desc = ""
        if run_florence:
            vis = self._get_florence_vis(entry, "full", entry.img_bgr)
            florence = self.hub.get_florence()
            if vis is not None and florence is not None:
                scene_desc = florence.caption(vis, detail="detailed")
                if scene_desc and not entry.grounded:
                    grounded_raw = florence.phrase_grounding(
                        vis, scene_desc, (entry.width, entry.height)
                    )
                    grounded: list[VisualElement] = []
                    for idx, g in enumerate(grounded_raw, 1):
                        sw = dominant_box_color(entry.img_bgr, g["box"])
                        grounded.append(
                            VisualElement(
                                id=f"g{idx}",
                                kind="object",
                                text=g["label"],
                                box=g["box"],
                                confidence=float(g.get("c", 0.75)),
                                color_hex=sw.hex,
                                color_name=sw.name,
                            )
                        )
                    entry.grounded = grounded
                    if triage.archetype == "photo_scene" and mode == "auto":
                        elements = [*grounded, *elements]

        top_colors = ", ".join(f"{c.name} ({c.hex} {round(c.ratio * 100)}%)" for c in triage.palette[:3])
        summary_parts = [f"Arquétipo: {triage.archetype} ({entry.width}x{entry.height})"]
        if top_colors:
            summary_parts.append(f"Paleta: {top_colors}")
        if scene_desc:
            summary_parts.append(f"Cena: {scene_desc}")
        else:
            summary_parts.append(f"Elementos detectados: {len(elements)}")
        summary = " | ".join(summary_parts)

        diff_result = None
        if compare_to:
            base = load_image(compare_to, self.store, self.settings)
            if not base.elements:
                base.elements = self._extract_ocr_and_ui(base.img_bgr, with_icons=True)
            diff_result = compare_images(
                base.img_bgr,
                entry.img_bgr,
                base.elements,
                entry.elements or elements,
                baseline_id=base.image_id,
                current_id=entry.image_id,
            )

        shown = elements[:max_elements]
        truncated = max(0, len(elements) - max_elements)
        compact = _format_compact(
            entry.image_id,
            entry.width,
            entry.height,
            triage.archetype,
            summary,
            shown,
            truncated=truncated,
        )
        ms = int((time.perf_counter() - t0) * 1000)

        return ImageInspection(
            image_id=entry.image_id,
            source=entry.source_label,
            triage=triage,
            summary=summary,
            elements=shown,
            truncated_elements=truncated,
            compact_text=compact,
            diff=diff_result,
            ms=ms,
        )

    def get_spatial_map(
        self,
        source: str,
        *,
        region: str | list[int] | None = None,
        width_chars: int = 100,
        include_icons: bool = True,
    ) -> SpatialMapResult:
        """Approach 2: reconstruct 2D text grid preserving horizontal alignment and columns."""
        t0 = time.perf_counter()
        entry = load_image(source, self.store, self.settings)
        x, y, w, h = resolve_region(region, entry)
        is_full = x == 0 and y == 0 and w == entry.width and h == entry.height

        if is_full and entry.elements:
            elems = entry.elements
        else:
            crop = entry.img_bgr[y : y + h, x : x + w]
            elems = self._extract_ocr_and_ui(crop, with_icons=include_icons, annotate_colors=False)
            if is_full:
                entry.elements = elems

        grid_text = build_spatial_map(
            elems,
            w,
            h,
            width_chars=width_chars,
            include_icons=include_icons,
        )
        return SpatialMapResult(
            image_id=entry.image_id,
            region=[x, y, w, h],
            width_chars=width_chars,
            element_count=len(elems),
            spatial_map=grid_text,
            ms=int((time.perf_counter() - t0) * 1000),
        )

    def get_scene_graph(
        self,
        source: str,
        *,
        region: str | list[int] | None = None,
        extra_prompts: list[str] | None = None,
    ) -> SceneGraphResult:
        """Approach 3: structured Scene Graph with entities, real #HEX colors, zones, and relations."""
        t0 = time.perf_counter()
        entry = load_image(source, self.store, self.settings)
        x, y, w, h = resolve_region(region, entry)
        is_full = x == 0 and y == 0 and w == entry.width and h == entry.height
        crop = entry.img_bgr if is_full else entry.img_bgr[y : y + h, x : x + w]
        crop_key = "full" if is_full else f"crop:{x},{y},{w},{h}"

        summary = ""
        raw_entities: list[dict] = []

        florence = self.hub.get_florence()
        vis = self._get_florence_vis(entry, crop_key, crop) if florence is not None else None
        if florence is not None and vis is not None:
            summary = florence.caption(vis, detail="more")
            grounded = florence.phrase_grounding(vis, summary, (w, h))
            if not grounded:
                grounded = florence.dense_regions(vis, (w, h))
            for item in grounded:
                raw_entities.append({**item, "engine": "florence"})

        if extra_prompts:
            owl = self.hub.get_owl()
            if owl is not None:
                dets = owl.detect(crop, extra_prompts)
                for d in dets:
                    raw_entities.append(
                        {
                            "label": d["txt"],
                            "box": d["box"],
                            "c": d["c"],
                            "engine": "owlv2",
                        }
                    )

        ocr_elems = self._extract_ocr_and_ui(crop, with_icons=False, annotate_colors=False)
        sg = build_scene_graph(
            crop,
            image_id=entry.image_id,
            region=[x, y, w, h],
            summary=summary or "Análise determinística local (sem modelo Florence-2 carregado).",
            raw_entities=raw_entities,
            ocr_texts=ocr_elems,
        )
        sg.ms = int((time.perf_counter() - t0) * 1000)

        if is_full:
            entry.grounded = [
                VisualElement(
                    id=e.id,
                    kind="object",
                    text=e.label,
                    box=e.box,
                    confidence=e.confidence,
                    color_hex=e.color_hex,
                    color_name=e.color_name,
                )
                for e in sg.entities
            ]
        return sg

    def zoom_inspect(
        self,
        source: str,
        region: str | list[int],
        *,
        focus: Literal["auto", "ocr", "visual", "all"] = "auto",
        upscale: bool = True,
        enhance_contrast: bool = False,
    ) -> ZoomResult:
        """Pass 2 Fovea: native-res crop with Lanczos4 upscale, CLAHE, fine OCR, hex colors, and description."""
        t0 = time.perf_counter()
        entry = load_image(source, self.store, self.settings)
        pad = 8 if isinstance(region, str) and region.startswith(("e", "g", "o")) else 0
        x, y, w, h = resolve_region(region, entry, pad=pad)
        crop = entry.img_bgr[y : y + h, x : x + w]

        palette = extract_palette(crop, k=4)
        ocr_elems: list[VisualElement] = []
        scale_used = 1.0

        if focus in ("auto", "ocr", "all"):
            proc, scale_used = preprocess_for_zoom(
                crop, upscale=upscale, enhance_contrast=enhance_contrast
            )
            ocr = self.hub.get_ocr()
            raw_ocr = ocr.run(proc, min_conf=0.35, scale_back=scale_used)
            for idx, item in enumerate(raw_ocr, 1):
                sw = dominant_box_color(crop, item["box"])
                bx, by, bw, bh = item["box"]
                ocr_elems.append(
                    VisualElement(
                        id=f"z{idx}",
                        kind="text",
                        text=item["txt"],
                        box=[bx + x, by + y, bw, bh],
                        confidence=float(item["c"]),
                        color_hex=sw.hex,
                        color_name=sw.name,
                    )
                )

        description = ""
        if focus in ("visual", "all") or (focus == "auto" and not ocr_elems):
            florence = self.hub.get_florence()
            if florence is not None:
                crop_key = f"zoom:{x},{y},{w},{h}"
                vis = self._get_florence_vis(entry, crop_key, crop)
                if vis is not None:
                    description = florence.caption(vis, detail="detailed")

        compact_lines = [f"#zoom {entry.image_id} box={x},{y},{w},{h} scale={scale_used:.1f}x"]
        if palette:
            compact_lines.append(
                "colors: " + ", ".join(f"{c.name}({c.hex})" for c in palette[:3])
            )
        if description:
            compact_lines.append(f"visual: {description}")
        for el in ocr_elems:
            compact_lines.append(f'{el.id} "{el.text}" {",".join(map(str, el.box))} {el.confidence:.2f}')

        return ZoomResult(
            image_id=entry.image_id,
            resolved_box=[x, y, w, h],
            upscale_factor=round(scale_used, 2),
            enhanced_contrast=enhance_contrast,
            palette=palette,
            ocr_elements=ocr_elems,
            description=description,
            compact_text="\n".join(compact_lines),
            ms=int((time.perf_counter() - t0) * 1000),
        )

    def ask_visual(
        self,
        source: str,
        question: str,
        *,
        verify_objects: list[str] | None = None,
        region: str | list[int] | None = None,
    ) -> VisualAnswer:
        """Approach 1 hardened: Florence-2 VQA + grounding cross-checked with RapidOCR and OWLv2."""
        t0 = time.perf_counter()
        entry = load_image(source, self.store, self.settings)
        x, y, w, h = resolve_region(region, entry)
        is_full = x == 0 and y == 0 and w == entry.width and h == entry.height
        crop = entry.img_bgr if is_full else entry.img_bgr[y : y + h, x : x + w]
        crop_key = "full" if is_full else f"crop:{x},{y},{w},{h}"

        notes: list[str] = []
        vqa_answer = ""
        grounded_ev: list[VisualElement] = []

        florence = self.hub.get_florence()
        if florence is None:
            notes.append("Modelo Florence-2 ausente; usando apenas OCR e detector open-vocabulary.")
        else:
            vis = self._get_florence_vis(entry, crop_key, crop)
            if vis is not None:
                vqa_answer = florence.vqa(vis, question)
                raw_g = florence.phrase_grounding(vis, question, (w, h))
                for idx, g in enumerate(raw_g, 1):
                    sw = dominant_box_color(crop, g["box"])
                    gx, gy, gw, gh = g["box"]
                    grounded_ev.append(
                        VisualElement(
                            id=f"g{idx}",
                            kind="object",
                            text=g["label"],
                            box=[gx + x, gy + y, gw, gh],
                            confidence=float(g.get("c", 0.75)),
                            color_hex=sw.hex,
                            color_name=sw.name,
                        )
                    )

        ocr_elems = _shift_elements(
            self._extract_ocr_and_ui(crop, with_icons=False, annotate_colors=False, id_prefix="t"),
            x,
            y,
        )
        if ocr_elems and vqa_answer:
            notes.append(
                "Texto determinístico extraído via RapidOCR incluído em ocr_context para validar números/rótulos."
            )

        verified_counts: dict[str, int] = {}
        verified_dets: list[VisualElement] = []
        if verify_objects:
            owl = self.hub.get_owl()
            if owl is None:
                notes.append("OWLv2 (open_detector) ausente; contagem de objetos não verificada.")
            else:
                dets = owl.detect(crop, verify_objects)
                for prompt in verify_objects:
                    p_clean = prompt.strip()
                    if p_clean:
                        verified_counts[p_clean] = 0
                for idx, d in enumerate(dets, 1):
                    verified_counts[d["txt"]] = verified_counts.get(d["txt"], 0) + 1
                    dx, dy, dw, dh = d["box"]
                    sw = dominant_box_color(crop, d["box"])
                    verified_dets.append(
                        VisualElement(
                            id=f"o{idx}",
                            kind="object",
                            text=d["txt"],
                            box=[dx + x, dy + y, dw, dh],
                            confidence=float(d["c"]),
                            color_hex=sw.hex,
                            color_name=sw.name,
                        )
                    )
                if is_full:
                    entry.owl_objects = verified_dets

        return VisualAnswer(
            image_id=entry.image_id,
            region=[x, y, w, h],
            question=question,
            vqa_answer=vqa_answer,
            grounded_evidence=grounded_ev,
            ocr_context=ocr_elems[:20],
            verified_counts=verified_counts,
            verified_detections=verified_dets,
            notes=notes,
            ms=int((time.perf_counter() - t0) * 1000),
        )

    def vectorize_region(
        self,
        source: str,
        *,
        region: str | list[int] | None = None,
        max_tokens: int = 1500,
        mode: Literal["vtracer", "contours", "auto"] = "vtracer",
    ) -> SvgResult:
        """Approach 4: vectorize icons, logos, or diagrams into semantic SVG + OCR <text>."""
        t0 = time.perf_counter()
        entry = load_image(source, self.store, self.settings)
        x, y, w, h = resolve_region(region, entry)
        is_full = x == 0 and y == 0 and w == entry.width and h == entry.height
        crop = entry.img_bgr if is_full else entry.img_bgr[y : y + h, x : x + w]

        ocr_raw = self.hub.get_ocr().run(crop, min_conf=self.settings.default_ocr_min_conf)
        ocr_elems = [
            VisualElement(
                id=f"s{idx}",
                kind="text",
                text=item["txt"],
                box=item["box"],
                confidence=float(item["c"]),
            )
            for idx, item in enumerate(ocr_raw, 1)
        ]

        res = vectorize_image(crop, ocr_elems, max_tokens=max_tokens, mode=mode)
        res.image_id = entry.image_id
        res.region = [x, y, w, h]
        res.ms = int((time.perf_counter() - t0) * 1000)
        return res
