from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 240
DEFAULT_CREATE_TIMEOUT_SECONDS = 900
DEFAULT_SERVER_START_TIMEOUT_SECONDS = 45
DEFAULT_MODEL_KEEP_ALIVE = "30m"

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
CAPTION_MODES = ("short", "normal", "dense")


@dataclass(frozen=True)
class AppConfig:
    input_dir: Path
    models_dir: Path
    model_path: Path
    overwrite: bool
    mode: str
    extensions: tuple[str, ...]
    keep_model: bool
    verbose: bool
    ollama_host: str = DEFAULT_OLLAMA_HOST
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS
    create_timeout_seconds: int = DEFAULT_CREATE_TIMEOUT_SECONDS
    server_start_timeout_seconds: int = DEFAULT_SERVER_START_TIMEOUT_SECONDS
    model_keep_alive: str = DEFAULT_MODEL_KEEP_ALIVE
