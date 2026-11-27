"""2D ASCII spatial grid reconstruction preserving columns, indentation, and UI controls."""

from __future__ import annotations

from statistics import median

from mcp_falcao_peregrino.models import VisualElement


def _format_token(el: VisualElement) -> str:
    txt = " ".join(el.text.split())
    if el.kind == "button":
        return f"[{txt or el.id}]"
    if el.kind == "icon":
        return f"(icon#{el.id})"
    return txt or f"({el.kind}#{el.id})"


def build_spatial_map(
    elements: list[VisualElement],
    img_w: int,
    img_h: int,
    *,
    width_chars: int = 100,
    include_icons: bool = True,
) -> str:
    """Reconstruct a faithful 2D text grid preserving horizontal alignment and row separation."""
    filtered = [el for el in elements if include_icons or el.kind != "icon"]
    if not filtered:
        return "(sem elementos detectados nesta região)"

    # Sort top-to-bottom then left-to-right.
    ordered = sorted(filtered, key=lambda e: (e.box[1] + e.box[3] / 2.0, e.box[0]))

    rows: list[list[VisualElement]] = []
    row_centers: list[float] = []
    row_heights: list[float] = []

    for el in ordered:
        _, y, _, h = el.box
        cy = y + h / 2.0
        placed = False
        for idx, (rcy, rh) in enumerate(zip(row_centers, row_heights)):
            tol = max(10.0, 0.55 * min(rh, float(max(1, h))))
            if abs(cy - rcy) <= tol:
                rows[idx].append(el)
                # Update running average center & height
                n = len(rows[idx])
                row_centers[idx] = (rcy * (n - 1) + cy) / n
                row_heights[idx] = max(rh, float(h))
                placed = True
                break
        if not placed:
            rows.append([el])
            row_centers.append(cy)
            row_heights.append(float(max(1, h)))

    # Sort rows top-to-bottom
    paired = sorted(zip(row_centers, row_heights, rows), key=lambda t: t[0])
    typical_h = median([h for _, h, _ in paired]) if paired else 20.0

    lines: list[str] = []
    prev_cy: float | None = None
    safe_w = max(1, img_w)

    for cy, _, row in paired:
        if prev_cy is not None and (cy - prev_cy) > max(24.0, typical_h * 1.9):
            lines.append("")
        prev_cy = cy

        row_sorted = sorted(row, key=lambda e: e.box[0])
        buf: list[str] = []
        cursor = 0
        for el in row_sorted:
            token = _format_token(el)
            target_col = round(el.box[0] / safe_w * width_chars)
            target_col = max(0, min(width_chars - 1, target_col))
            if cursor == 0:
                pad = target_col
            else:
                pad = max(1, target_col - cursor)
            buf.append(" " * pad)
            buf.append(token)
            cursor = (cursor + pad) + len(token)
        lines.append("".join(buf).rstrip())

    return "\n".join(lines)
