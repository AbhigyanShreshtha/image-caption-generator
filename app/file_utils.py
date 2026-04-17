from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from app.config import SUPPORTED_EXTENSIONS


def validate_directory(path: Path, label: str) -> None:
    if not path.exists():
        raise ValueError(f"{label} does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"{label} is not a directory: {path}")


def parse_extension_filter(raw_extensions: str | None) -> tuple[str, ...]:
    if raw_extensions is None:
        return SUPPORTED_EXTENSIONS

    parts = [part.strip().lower() for part in raw_extensions.split(",")]
    normalized = []
    for part in parts:
        if not part:
            continue
        extension = part if part.startswith(".") else f".{part}"
        normalized.append(extension)

    if not normalized:
        raise ValueError(
            "--extensions was provided but no valid extensions were parsed. "
            f"Supported values: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    invalid = sorted({extension for extension in normalized if extension not in SUPPORTED_EXTENSIONS})
    if invalid:
        raise ValueError(
            f"Unsupported extensions: {', '.join(invalid)}. "
            f"Supported values: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    return tuple(dict.fromkeys(normalized))


def resolve_model_path(models_dir: Path, explicit_model_path: str | None) -> Path:
    if explicit_model_path:
        model_path = Path(explicit_model_path).expanduser().resolve()
        _validate_model_file(model_path)
        return model_path

    gguf_files = sorted(
        path.resolve()
        for path in models_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".gguf"
    )

    if len(gguf_files) == 1:
        return gguf_files[0]

    if not gguf_files:
        safetensors_files = sorted(
            path.name
            for path in models_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".safetensors"
        )
        if safetensors_files:
            raise ValueError(
                "No GGUF model found. This Ollama workflow expects a GGUF file, "
                "but found safetensors instead: "
                f"{', '.join(safetensors_files)}. Convert the model to GGUF first."
            )
        raise ValueError(
            f"No GGUF model found in {models_dir}. Place exactly one GGUF file there "
            "or pass --model-path."
        )

    names = ", ".join(path.name for path in gguf_files)
    raise ValueError(
        f"Found multiple GGUF models in {models_dir}: {names}. "
        "Pass --model-path to choose one explicitly."
    )


def list_image_files(input_dir: Path, extensions: tuple[str, ...]) -> list[Path]:
    allowed = {extension.lower() for extension in extensions}
    files = [
        path.resolve()
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in allowed
    ]
    return sorted(files, key=lambda path: path.name.lower())


def validate_image_file(image_path: Path) -> None:
    try:
        with Image.open(image_path) as image:
            image.verify()
    except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unreadable image file: {image_path.name}") from exc


def caption_output_path(image_path: Path) -> Path:
    return image_path.with_suffix(".txt")


def clean_caption_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [segment.strip() for segment in re.split(r"\n{2,}", normalized) if segment.strip()]
    collapsed = [re.sub(r"\s+", " ", paragraph).strip() for paragraph in paragraphs]
    cleaned = "\n\n".join(part for part in collapsed if part)
    if not cleaned:
        raise ValueError("Caption response was empty after cleanup.")
    return cleaned


def write_text_atomic(output_path: Path, text: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output_path.parent,
        delete=False,
        suffix=".tmp",
    ) as handle:
        handle.write(text.rstrip() + "\n")
        temp_path = Path(handle.name)

    temp_path.replace(output_path)


def sanitize_name(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "model"


def stable_file_hash(path: Path, length: int = 10) -> str:
    stat = path.stat()
    payload = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _validate_model_file(model_path: Path) -> None:
    if not model_path.exists():
        raise ValueError(f"Model file does not exist: {model_path}")
    if not model_path.is_file():
        raise ValueError(f"Model path is not a file: {model_path}")

    suffix = model_path.suffix.lower()
    if suffix == ".safetensors":
        raise ValueError(
            "Safetensors are not supported in this Ollama workflow. "
            "This app expects a GGUF file. Convert the model to GGUF first."
        )
    if suffix != ".gguf":
        raise ValueError(
            f"Unsupported model file extension '{model_path.suffix}'. "
            "This app expects a GGUF file."
        )
