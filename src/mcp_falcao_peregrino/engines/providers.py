"""ONNX Runtime execution providers and lazy ModelHub with idle VRAM unloading."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import onnxruntime as ort

from mcp_falcao_peregrino.utils.stdio_guard import redirect_stdout_to_stderr

if TYPE_CHECKING:
    from mcp_falcao_peregrino.engines.florence_engine import FlorenceEngine
    from mcp_falcao_peregrino.engines.ocr_engine import OcrEngine
    from mcp_falcao_peregrino.engines.owl_engine import OwlEngine
    from mcp_falcao_peregrino.engines.ui_detector import IconDetector


def onnx_providers() -> list[str]:
    """Return prioritized ONNX Runtime providers available on this machine."""
    avail = ort.get_available_providers()
    preferred = [
        p
        for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
        if p in avail
    ]
    return preferred or ["CPUExecutionProvider"]


def session_options() -> ort.SessionOptions:
    """Create quiet ONNX Runtime SessionOptions so C++ logs never pollute stdio."""
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return opts


class ModelHub:
    """Lazy-loading manager for RapidOCR, OmniParser YOLOv8n, Florence-2, and OWLv2."""

    def __init__(self, models_dir: Path, idle_unload_seconds: int = 300) -> None:
        self.models_dir = Path(models_dir)
        self.idle_unload_seconds = idle_unload_seconds
        self._ocr: OcrEngine | None = None
        self._ui: IconDetector | None = None
        self._florence: FlorenceEngine | None = None
        self._owl: OwlEngine | None = None
        self._last_used: dict[str, float] = {}

    @property
    def ui_model_path(self) -> Path:
        return self.models_dir / "ui_detector" / "icon_detect.onnx"

    @property
    def florence_dir(self) -> Path:
        return self.models_dir / "captioner"

    @property
    def owl_dir(self) -> Path:
        return self.models_dir / "open_detector"

    def has_ui_detector(self) -> bool:
        return self.ui_model_path.exists()

    def has_florence(self) -> bool:
        return (self.florence_dir / "onnx" / "decoder_model.onnx").exists() and (
            self.florence_dir / "onnx" / "vision_encoder.onnx"
        ).exists()

    def has_owl(self) -> bool:
        return (self.owl_dir / "onnx" / "model.onnx").exists()

    def get_ocr(self) -> OcrEngine:
        self.unload_idle()
        if self._ocr is None:
            from mcp_falcao_peregrino.engines.ocr_engine import OcrEngine

            with redirect_stdout_to_stderr():
                self._ocr = OcrEngine()
        self._last_used["ocr"] = time.monotonic()
        return self._ocr

    def get_ui_detector(self) -> IconDetector | None:
        self.unload_idle()
        if not self.has_ui_detector():
            return None
        if self._ui is None:
            from mcp_falcao_peregrino.engines.ui_detector import IconDetector

            with redirect_stdout_to_stderr():
                self._ui = IconDetector(self.ui_model_path)
        self._last_used["ui"] = time.monotonic()
        return self._ui

    def get_florence(self) -> FlorenceEngine | None:
        self.unload_idle()
        if not self.has_florence():
            return None
        if self._florence is None:
            from mcp_falcao_peregrino.engines.florence_engine import FlorenceEngine

            with redirect_stdout_to_stderr():
                self._florence = FlorenceEngine(self.florence_dir)
        self._last_used["florence"] = time.monotonic()
        return self._florence

    def get_owl(self) -> OwlEngine | None:
        self.unload_idle()
        if not self.has_owl():
            return None
        if self._owl is None:
            from mcp_falcao_peregrino.engines.owl_engine import OwlEngine

            with redirect_stdout_to_stderr():
                self._owl = OwlEngine(self.owl_dir)
        self._last_used["owl"] = time.monotonic()
        return self._owl

    def unload_idle(self, now: float | None = None) -> list[str]:
        """Release heavy ONNX sessions (Florence-2, OWLv2) after idle timeout."""
        if self.idle_unload_seconds <= 0:
            return []
        current = time.monotonic() if now is None else now
        unloaded: list[str] = []
        for key, attr in (("florence", "_florence"), ("owl", "_owl")):
            inst = getattr(self, attr)
            last = self._last_used.get(key)
            if inst is not None and last is not None and (current - last) > self.idle_unload_seconds:
                setattr(self, attr, None)
                self._last_used.pop(key, None)
                unloaded.append(key)
        return unloaded

    def unload_all(self) -> None:
        """Explicitly release all loaded ONNX engine instances."""
        self._ocr = None
        self._ui = None
        self._florence = None
        self._owl = None
        self._last_used.clear()

    def status(self) -> dict[str, object]:
        """Return availability and runtime provider diagnostics."""
        providers = onnx_providers()
        return {
            "models_dir": str(self.models_dir),
            "providers": providers,
            "has_directml": "DmlExecutionProvider" in providers,
            "available": {
                "ocr": True,
                "ui_detector": self.has_ui_detector(),
                "florence": self.has_florence(),
                "owl": self.has_owl(),
            },
            "loaded": {
                "ocr": self._ocr is not None,
                "ui_detector": self._ui is not None,
                "florence": self._florence is not None,
                "owl": self._owl is not None,
            },
        }
