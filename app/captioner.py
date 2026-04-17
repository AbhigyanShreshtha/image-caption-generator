from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from app.config import AppConfig
from app.file_utils import (
    caption_output_path,
    clean_caption_text,
    validate_image_file,
    write_text_atomic,
)
from app.ollama_manager import OllamaManager
from app.prompts import build_caption_prompt, generation_options


@dataclass
class BatchStats:
    images_found: int = 0
    captions_written: int = 0
    skipped: int = 0
    failures: int = 0

    @property
    def attempted(self) -> int:
        return self.captions_written + self.failures


class Captioner:
    def __init__(self, config: AppConfig, ollama: OllamaManager, logger: logging.Logger) -> None:
        self.config = config
        self.ollama = ollama
        self.logger = logger
        self.prompt = build_caption_prompt(config.mode)
        self.options = generation_options(config.mode)

    def run(self, image_paths: list[Path]) -> BatchStats:
        stats = BatchStats(images_found=len(image_paths))

        for index, image_path in enumerate(image_paths, start=1):
            output_path = caption_output_path(image_path)
            if output_path.exists() and not self.config.overwrite:
                stats.skipped += 1
                self.logger.info("[%s/%s] Skipped %s because %s already exists", index, stats.images_found, image_path.name, output_path.name)
                continue

            try:
                validate_image_file(image_path)
                caption = self.ollama.generate_caption(image_path, self.prompt, self.options)
                cleaned_caption = clean_caption_text(caption)
                write_text_atomic(output_path, cleaned_caption)
            except Exception as exc:
                stats.failures += 1
                self.logger.error("[%s/%s] Failed %s: %s", index, stats.images_found, image_path.name, exc)
                continue

            stats.captions_written += 1
            self.logger.info("[%s/%s] Wrote %s", index, stats.images_found, output_path.name)

        return stats
