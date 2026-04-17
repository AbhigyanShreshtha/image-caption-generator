from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.captioner import Captioner, BatchStats
from app.config import AppConfig, CAPTION_MODES
from app.file_utils import (
    list_image_files,
    parse_extension_filter,
    resolve_model_path,
    validate_directory,
)
from app.logger import configure_logging
from app.ollama_manager import OllamaError, OllamaManager


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-caption images in a folder with a local vision-capable GGUF model loaded through Ollama."
    )
    parser.add_argument("--input-dir", default="./input", help="Directory containing input images.")
    parser.add_argument("--models-dir", default="./models", help="Directory containing local GGUF models.")
    parser.add_argument("--model-path", help="Explicit path to a GGUF model file.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .txt caption files.")
    parser.add_argument(
        "--mode",
        default="normal",
        choices=CAPTION_MODES,
        help="Caption detail mode.",
    )
    parser.add_argument(
        "--extensions",
        help="Optional comma-separated image extension filter, for example: jpg,png,webp",
    )
    parser.add_argument(
        "--keep-model",
        action="store_true",
        help="Keep the temporary Ollama model instead of unloading and removing it after the run.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> AppConfig:
    input_dir = Path(args.input_dir).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()

    validate_directory(input_dir, "Input directory")
    validate_directory(models_dir, "Models directory")

    extensions = parse_extension_filter(args.extensions)
    model_path = resolve_model_path(models_dir=models_dir, explicit_model_path=args.model_path)

    return AppConfig(
        input_dir=input_dir,
        models_dir=models_dir,
        model_path=model_path,
        overwrite=args.overwrite,
        mode=args.mode,
        extensions=extensions,
        keep_model=args.keep_model,
        verbose=args.verbose,
    )


def main() -> int:
    args = parse_args()
    logger = configure_logging(args.verbose)

    try:
        config = build_config(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    image_paths = list_image_files(config.input_dir, config.extensions)
    if not image_paths:
        print(
            f"Error: No supported images were found in {config.input_dir}. "
            f"Supported extensions: {', '.join(config.extensions)}",
            file=sys.stderr,
        )
        return 2

    logger.info("Found %s image(s) in %s", len(image_paths), config.input_dir)
    logger.info("Using model file %s", config.model_path)

    manager = OllamaManager(config=config, logger=logger)
    stats = BatchStats(images_found=len(image_paths))
    should_print_summary = False

    try:
        manager.setup()
        should_print_summary = True
        captioner = Captioner(config=config, ollama=manager, logger=logger)
        stats = captioner.run(image_paths)
    except KeyboardInterrupt:
        logger.error("Interrupted by user.")
        return_code = 130
    except OllamaError as exc:
        logger.error("Ollama error: %s", exc)
        return_code = 1
    finally:
        manager.cleanup()
        if should_print_summary:
            _print_summary(stats)

    if "return_code" in locals():
        return return_code

    if stats.attempted > 0 and stats.captions_written == 0 and stats.failures == stats.attempted:
        return 1

    return 0


def _print_summary(stats: BatchStats) -> None:
    print()
    print("Summary")
    print(f"Images found: {stats.images_found}")
    print(f"Captions written: {stats.captions_written}")
    print(f"Skipped: {stats.skipped}")
    print(f"Failures: {stats.failures}")


if __name__ == "__main__":
    raise SystemExit(main())
