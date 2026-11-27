"""Image loading (local, HTTP/HTTPS with SSRF protection, clipboard, base64), LRU store, and hybrid region resolution."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import re
import socket
from collections import OrderedDict
from dataclasses import dataclass, field
from io import BytesIO
from urllib.parse import urljoin, urlparse

import cv2
import httpx
import numpy as np
from PIL import Image, ImageGrab, ImageOps

from mcp_falcao_peregrino.config import FalcaoSettings, validate_file_path
from mcp_falcao_peregrino.models import TriageResult, VisualElement


@dataclass
class CachedImage:
    """In-memory session state for a loaded image and its extracted representations."""

    image_id: str
    source_label: str
    img_bgr: np.ndarray
    width: int
    height: int
    triage: TriageResult | None = None
    elements: list[VisualElement] = field(default_factory=list)
    grounded: list[VisualElement] = field(default_factory=list)
    owl_objects: list[VisualElement] = field(default_factory=list)
    florence_vis_cache: dict[str, np.ndarray] = field(default_factory=dict)


class ImageSessionStore:
    """Bounded LRU store mapping image_id -> CachedImage."""

    def __init__(self, max_items: int = 16) -> None:
        self.max_items = max(1, max_items)
        self._items: OrderedDict[str, CachedImage] = OrderedDict()

    def get(self, image_id: str) -> CachedImage | None:
        item = self._items.get(image_id)
        if item is not None:
            self._items.move_to_end(image_id)
        return item

    def put(self, entry: CachedImage) -> None:
        self._items[entry.image_id] = entry
        self._items.move_to_end(entry.image_id)
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)

    def clear(self) -> int:
        count = len(self._items)
        self._items.clear()
        return count

    def stats(self) -> dict[str, int]:
        vis_cached = sum(len(v.florence_vis_cache) for v in self._items.values())
        return {
            "cached_images": len(self._items),
            "max_cached_images": self.max_items,
            "florence_embeddings_cached": vis_cached,
        }


def is_private_or_reserved_ip(host: str) -> bool:
    """Return True if host resolves to a private, loopback, link-local, or reserved IP."""
    clean = host.strip().strip("[]")
    if not clean:
        return True
    try:
        ip = ipaddress.ip_address(clean)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(clean, None)
    except socket.gaierror as exc:
        raise ValueError(f"Não foi possível resolver o host '{clean}': {exc}") from exc

    if not infos:
        return True

    for info in infos:
        addr_str = str(info[4][0]).split("%", 1)[0]
        ip = ipaddress.ip_address(addr_str)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return True
    return False


def download_image_bytes(
    url: str,
    settings: FalcaoSettings,
    *,
    max_redirects: int = 5,
) -> bytes:
    """Download image bytes over HTTP(S) with SSRF guard, redirect checks, and size limit."""
    current = url
    max_bytes = settings.max_download_bytes

    with httpx.Client(timeout=settings.url_timeout_seconds, follow_redirects=False) as client:
        for _ in range(max_redirects + 1):
            parsed = urlparse(current)
            if parsed.scheme not in ("http", "https"):
                raise ValueError(f"Esquema de URL não suportado: '{parsed.scheme}'")
            if not parsed.hostname:
                raise ValueError(f"URL inválida (sem host): {current}")
            if not settings.allow_private_urls and is_private_or_reserved_ip(parsed.hostname):
                raise PermissionError(
                    f"Acesso bloqueado por proteção SSRF para host privado/local: '{parsed.hostname}'"
                )

            with client.stream("GET", current) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        raise ValueError("Redirecionamento HTTP sem cabeçalho Location")
                    current = urljoin(current, location)
                    continue

                resp.raise_for_status()
                cl_header = resp.headers.get("content-length")
                if cl_header and cl_header.isdigit() and int(cl_header) > max_bytes:
                    raise ValueError(
                        f"Imagem excede o limite máximo de {max_bytes} bytes (Content-Length={cl_header})."
                    )

                buf = bytearray()
                for chunk in resp.iter_bytes(chunk_size=65536):
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise ValueError(
                            f"Download interrompido: imagem excedeu o limite de {max_bytes} bytes."
                        )
                return bytes(buf)

    raise ValueError(f"Excesso de redirecionamentos HTTP (> {max_redirects}) ao baixar {url}")


def decode_image_bytes(raw: bytes) -> np.ndarray:
    """Validate and decode raw image bytes into BGR uint8 numpy array."""
    try:
        with Image.open(BytesIO(raw)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            if pil_img.mode in ("RGBA", "LA") or (
                pil_img.mode == "P" and "transparency" in pil_img.info
            ):
                rgba = pil_img.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb = pil_img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise ValueError(f"Conteúdo não é uma imagem válida ou está corrompido: {exc}") from exc


def load_image(
    source: str,
    store: ImageSessionStore,
    settings: FalcaoSettings,
) -> CachedImage:
    """Load an image from cached image_id, http(s)://, clipboard:, data:image/...;base64, or file path."""
    src = source.strip()
    if not src:
        raise ValueError("Parâmetro 'source' vazio.")

    cached = store.get(src)
    if cached is not None:
        return cached

    raw: bytes
    label: str
    if src.startswith(("http://", "https://")):
        raw = download_image_bytes(src, settings)
        label = src
    elif src.casefold() == "clipboard:":
        clip = ImageGrab.grabclipboard()
        if isinstance(clip, list) and clip:
            path = validate_file_path(clip[0], settings)
            raw = path.read_bytes()
            label = f"clipboard:{path.name}"
        elif isinstance(clip, Image.Image):
            buf = BytesIO()
            clip.save(buf, format="PNG")
            raw = buf.getvalue()
            label = "clipboard:"
        else:
            raise ValueError("Nenhuma imagem encontrada na área de transferência (clipboard:).")
    elif src.startswith("data:image/"):
        if ";base64," not in src:
            raise ValueError("URI data:image deve usar codificação ;base64,")
        _, b64_part = src.split(";base64,", 1)
        try:
            raw = base64.b64decode(b64_part, validate=True)
        except Exception as exc:
            raise ValueError(f"Base64 inválido em data URI: {exc}") from exc
        if len(raw) > settings.max_download_bytes:
            raise ValueError("Imagem base64 excede o limite de tamanho configurado.")
        label = "data:image/base64"
    else:
        path = validate_file_path(src, settings)
        raw = path.read_bytes()
        label = str(path)

    image_id = hashlib.sha256(raw).hexdigest()[:12]
    existing = store.get(image_id)
    if existing is not None:
        return existing

    img_bgr = decode_image_bytes(raw)
    h, w = img_bgr.shape[:2]
    entry = CachedImage(
        image_id=image_id,
        source_label=label,
        img_bgr=img_bgr,
        width=w,
        height=h,
    )
    store.put(entry)
    return entry


_NAMED_ZONES: dict[str, tuple[float, float, float, float]] = {
    "full": (0.0, 0.0, 1.0, 1.0),
    "top-left": (0.0, 0.0, 0.5, 0.5),
    "top": (0.2, 0.0, 0.8, 0.4),
    "top-right": (0.5, 0.0, 1.0, 0.5),
    "left": (0.0, 0.2, 0.4, 0.8),
    "center": (0.2, 0.2, 0.8, 0.8),
    "right": (0.6, 0.2, 1.0, 0.8),
    "bottom-left": (0.0, 0.5, 0.5, 1.0),
    "bottom": (0.2, 0.6, 0.8, 1.0),
    "bottom-right": (0.5, 0.5, 1.0, 1.0),
    "top-half": (0.0, 0.0, 1.0, 0.5),
    "bottom-half": (0.0, 0.5, 1.0, 1.0),
    "left-half": (0.0, 0.0, 0.5, 1.0),
    "right-half": (0.5, 0.0, 1.0, 1.0),
}

_GRID_RE = re.compile(r"^grid:([a-dA-D])([1-4])$")
_NORM_RE = re.compile(r"^norm:(\d+(?:\.\d+)?),(\d+(?:\.\d+)?),(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)$")


def resolve_region(
    spec: str | list[int] | None,
    entry: CachedImage,
    pad: int = 0,
) -> tuple[int, int, int, int]:
    """Resolve hybrid region spec (element ID, zone name, grid:B3, norm:..., or [x,y,w,h]) to clamped pixels."""
    w_img, h_img = entry.width, entry.height
    if spec is None:
        return 0, 0, w_img, h_img

    if isinstance(spec, (list, tuple)):
        if len(spec) != 4:
            raise ValueError(f"Caixa de pixels deve ter 4 inteiros [x, y, w, h]; recebido: {spec}")
        x, y, w, h = (int(spec[0]), int(spec[1]), int(spec[2]), int(spec[3]))
        if w <= 0 or h <= 0:
            raise ValueError(f"Largura e altura da região devem ser > 0; recebido: {spec}")
        if x >= w_img or y >= h_img or x + w <= 0 or y + h <= 0:
            raise ValueError(f"Região {[x, y, w, h]} totalmente fora da imagem {w_img}x{h_img}")
    elif isinstance(spec, str):
        key = spec.strip()
        low = key.casefold()
        if low in _NAMED_ZONES:
            fx0, fy0, fx1, fy1 = _NAMED_ZONES[low]
            x = round(fx0 * w_img)
            y = round(fy0 * h_img)
            w = max(1, round((fx1 - fx0) * w_img))
            h = max(1, round((fy1 - fy0) * h_img))
        elif m := _GRID_RE.match(key):
            col_idx = ord(m.group(1).upper()) - ord("A")
            row_idx = int(m.group(2)) - 1
            x = round(col_idx * w_img / 4.0)
            y = round(row_idx * h_img / 4.0)
            x2 = round((col_idx + 1) * w_img / 4.0)
            y2 = round((row_idx + 1) * h_img / 4.0)
            w, h = max(1, x2 - x), max(1, y2 - y)
        elif m := _NORM_RE.match(key):
            nx0, ny0, nx1, ny1 = (float(m.group(i)) for i in range(1, 5))
            if not (0 <= nx0 < nx1 <= 1000 and 0 <= ny0 < ny1 <= 1000):
                raise ValueError(f"Coordenadas norm inválidas (esperado 0..1000 com x0<x1, y0<y1): {spec}")
            x = round(nx0 / 1000.0 * w_img)
            y = round(ny0 / 1000.0 * h_img)
            x2 = round(nx1 / 1000.0 * w_img)
            y2 = round(ny1 / 1000.0 * h_img)
            w, h = max(1, x2 - x), max(1, y2 - y)
        else:
            all_elems = [*entry.elements, *entry.grounded, *entry.owl_objects]
            hit = next((el for el in all_elems if el.id == key), None)
            if hit is None:
                raise ValueError(
                    f"Região ou ID '{spec}' não encontrado. Use ID ('e1', 'g1', 'o1'), zona ('top-right'), "
                    "'grid:A1..D4', 'norm:x0,y0,x1,y1' ou [x, y, w, h]."
                )
            x, y, w, h = hit.box
    else:
        raise ValueError(f"Formato de região inválido: {spec!r}")

    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w_img, x + w + pad)
    y2 = min(h_img, y + h + pad)
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)
