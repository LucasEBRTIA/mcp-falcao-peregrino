"""Tests for HTTP(S) image loading, SSRF protection, size caps, and invalid payloads."""

from __future__ import annotations

import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from mcp_falcao_peregrino.config import FalcaoSettings
from mcp_falcao_peregrino.vision.loader import (
    ImageSessionStore,
    is_private_or_reserved_ip,
    load_image,
)


class _TestHandler(BaseHTTPRequestHandler):
    png_bytes: bytes = b""

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/valid.png":
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(self.png_bytes)))
            self.end_headers()
            self.wfile.write(self.png_bytes)
        elif self.path == "/large.png":
            payload = b"x" * 2048
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/text":
            body = b"<html>not an image</html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture
def local_http_server():
    img = np.full((64, 96, 3), (40, 120, 220), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    _TestHandler.png_bytes = buf.tobytes()

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_TestHandler))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def test_ssrf_blocks_private_and_link_local_by_default(local_http_server: str) -> None:
    assert is_private_or_reserved_ip("127.0.0.1")
    assert is_private_or_reserved_ip("169.254.169.254")
    assert is_private_or_reserved_ip("10.0.0.5")

    settings = FalcaoSettings(allow_private_urls=False)
    store = ImageSessionStore()

    with pytest.raises(PermissionError, match="SSRF"):
        load_image(f"{local_http_server}/valid.png", store, settings)

    with pytest.raises(PermissionError, match="SSRF"):
        load_image("http://169.254.169.254/latest/meta-data/", store, settings)


def test_http_download_succeeds_and_enforces_limits(local_http_server: str) -> None:
    settings = FalcaoSettings(allow_private_urls=True, max_download_bytes=1024)
    store = ImageSessionStore()

    entry = load_image(f"{local_http_server}/valid.png", store, settings)
    assert entry.width == 96
    assert entry.height == 64

    with pytest.raises(ValueError, match="limite"):
        load_image(f"{local_http_server}/large.png", store, settings)

    with pytest.raises(ValueError, match="imagem válida"):
        load_image(f"{local_http_server}/text", store, settings)
