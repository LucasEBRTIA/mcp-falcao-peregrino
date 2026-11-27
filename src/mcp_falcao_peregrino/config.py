"""Configuration settings, models directory resolution, and path validation."""

from __future__ import annotations

from pathlib import Path

from platformdirs import user_cache_dir
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_cache_dir() -> Path:
    return Path(user_cache_dir("mcp-falcao-peregrino", appauthor=False)) / "cache"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class FalcaoSettings(BaseSettings):
    """Runtime settings loaded from environment variables prefixed with FALCAO_."""

    model_config = SettingsConfigDict(
        env_prefix="FALCAO_",
        env_file=".env",
        extra="ignore",
    )

    models_dir: Path | None = None
    cache_dir: Path = Field(default_factory=_default_cache_dir)
    allowed_dirs: list[Path] = Field(default_factory=list)

    allow_private_urls: bool = False
    url_timeout_seconds: float = 15.0
    max_download_bytes: int = 25 * 1024 * 1024

    max_cached_images: int = 16
    idle_unload_seconds: int = 300
    default_ocr_min_conf: float = 0.5


def resolve_models_dir(settings: FalcaoSettings) -> Path:
    """Resolve the ONNX models directory without duplicating weights from mcp-coruja."""
    if settings.models_dir is not None:
        return Path(settings.models_dir).expanduser().resolve()

    repo_root = _repo_root()
    local_models = repo_root / "models"
    if local_models.is_dir() and any(
        (local_models / sub).exists() for sub in ("ui_detector", "captioner", "open_detector")
    ):
        return local_models.resolve()

    coruja_models = repo_root.parent / "mcp-coruja" / "models"
    if coruja_models.is_dir():
        return coruja_models.resolve()

    return (settings.cache_dir / "models").resolve()


def validate_file_path(path: str | Path, settings: FalcaoSettings) -> Path:
    """Resolve and validate that a path points to an existing readable file within allowed_dirs."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"O caminho não é um arquivo regular: {resolved}")

    if settings.allowed_dirs:
        allowed_roots = [d.expanduser().resolve() for d in settings.allowed_dirs]
        in_allowed = False
        for root in allowed_roots:
            try:
                resolved.relative_to(root)
                in_allowed = True
                break
            except ValueError:
                continue
        if not in_allowed:
            raise PermissionError(
                f"Acesso negado: '{resolved}' está fora dos diretórios permitidos (FALCAO_ALLOWED_DIRS)."
            )

    return resolved
