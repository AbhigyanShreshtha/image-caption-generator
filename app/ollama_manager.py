from __future__ import annotations

import base64
import logging
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import requests

from app.config import AppConfig
from app.file_utils import sanitize_name, stable_file_hash


class OllamaError(RuntimeError):
    """Raised when Ollama setup or inference fails."""


class OllamaManager:
    def __init__(self, config: AppConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.host = config.ollama_host.rstrip("/")
        self.session = requests.Session()
        self.model_name = self._build_model_name(config.model_path)
        self._started_server = False
        self._model_created = False
        self._server_process: subprocess.Popen[str] | None = None
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None

    @property
    def started_server(self) -> bool:
        return self._started_server

    def setup(self) -> None:
        self._ensure_ollama_binary()
        self._ensure_server()
        self._create_temporary_model()

    def cleanup(self) -> None:
        if self._model_created and not self.config.keep_model:
            self._unload_model()
            self._remove_temporary_model()

        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

        self._stop_server_if_needed()
        self.session.close()

    def generate_caption(self, image_path: Path, prompt: str, options: dict[str, int | float]) -> str:
        try:
            image_bytes = image_path.read_bytes()
        except OSError as exc:
            raise OllamaError(f"Could not read image bytes from {image_path.name}") from exc

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "images": [base64.b64encode(image_bytes).decode("ascii")],
            "stream": False,
            "keep_alive": self.config.model_keep_alive,
            "options": options,
        }

        try:
            response = self.session.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=(5, self.config.request_timeout_seconds),
            )
        except requests.RequestException as exc:
            raise OllamaError(f"Could not reach the Ollama API for {image_path.name}") from exc

        if response.status_code != 200:
            raise OllamaError(
                f"Ollama API returned HTTP {response.status_code} for {image_path.name}: {response.text.strip()}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaError(f"Ollama API returned non-JSON output for {image_path.name}") from exc

        if data.get("error"):
            raise OllamaError(str(data["error"]))

        caption = str(data.get("response", "")).strip()
        if not caption:
            raise OllamaError(f"Ollama returned an empty caption for {image_path.name}")

        return caption

    def _ensure_ollama_binary(self) -> None:
        if shutil.which("ollama") is None:
            raise OllamaError(
                "The 'ollama' binary was not found on PATH. Install Ollama first and ensure "
                "`ollama --version` works from this terminal."
            )

    def _ensure_server(self) -> None:
        if self._server_is_ready():
            self.logger.debug("Found an existing Ollama server.")
            return

        self.logger.info("Starting Ollama server...")
        self._server_process = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        self._started_server = True

        deadline = time.monotonic() + self.config.server_start_timeout_seconds
        while time.monotonic() < deadline:
            if self._server_process.poll() is not None:
                raise OllamaError("`ollama serve` exited before the server became ready.")
            if self._server_is_ready():
                self.logger.debug("Ollama server is ready.")
                return
            time.sleep(1)

        self._stop_server_if_needed()
        raise OllamaError(
            f"Ollama server did not become ready within {self.config.server_start_timeout_seconds} seconds."
        )

    def _server_is_ready(self) -> bool:
        try:
            response = self.session.get(f"{self.host}/api/tags", timeout=(3, 5))
        except requests.RequestException:
            return False
        return response.status_code == 200

    def _create_temporary_model(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory(prefix="accurate-captions-")
        temp_dir = Path(self._temp_dir.name)
        modelfile_path = temp_dir / "Modelfile"
        model_source_path = self._prepare_model_source(temp_dir)

        modelfile_path.write_text(f"FROM {model_source_path}\n", encoding="utf-8")
        self.logger.info("Creating temporary Ollama model %s", self.model_name)

        try:
            result = subprocess.run(
                ["ollama", "create", self.model_name, "-f", str(modelfile_path)],
                capture_output=True,
                text=True,
                timeout=self.config.create_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise OllamaError(
                f"`ollama create` timed out after {self.config.create_timeout_seconds} seconds."
            ) from exc

        if result.returncode != 0:
            details = "\n".join(part for part in (result.stdout.strip(), result.stderr.strip()) if part)
            raise OllamaError(f"Failed to create temporary Ollama model.\n{details}".strip())

        self._model_created = True

    def _prepare_model_source(self, temp_dir: Path) -> Path:
        linked_model_path = temp_dir / "model.gguf"
        try:
            os.symlink(self.config.model_path, linked_model_path)
            return linked_model_path
        except OSError:
            try:
                os.link(self.config.model_path, linked_model_path)
                return linked_model_path
            except OSError:
                return self.config.model_path

    def _unload_model(self) -> None:
        payload = {
            "model": self.model_name,
            "prompt": "",
            "stream": False,
            "keep_alive": 0,
        }
        try:
            response = self.session.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=(3, 15),
            )
            if response.status_code != 200:
                self.logger.debug("Model unload returned HTTP %s", response.status_code)
        except requests.RequestException as exc:
            self.logger.debug("Model unload request failed: %s", exc)

    def _remove_temporary_model(self) -> None:
        self.logger.debug("Removing temporary Ollama model %s", self.model_name)
        try:
            result = subprocess.run(
                ["ollama", "rm", self.model_name],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            self.logger.warning("Could not remove temporary Ollama model %s: %s", self.model_name, exc)
            return

        if result.returncode != 0:
            details = "\n".join(part for part in (result.stdout.strip(), result.stderr.strip()) if part)
            self.logger.warning(
                "Could not remove temporary Ollama model %s%s",
                self.model_name,
                f": {details}" if details else "",
            )

    def _stop_server_if_needed(self) -> None:
        if not self._started_server or self._server_process is None:
            return

        if self._server_process.poll() is not None:
            return

        self.logger.info("Stopping Ollama server started by this run...")
        try:
            os.killpg(self._server_process.pid, signal.SIGTERM)
            self._server_process.wait(timeout=10)
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self._server_process.pid, signal.SIGKILL)
                self._server_process.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                self.logger.warning("Could not fully stop the Ollama server process started by this run.")

    def _build_model_name(self, model_path: Path) -> str:
        base = sanitize_name(model_path.stem)
        suffix = stable_file_hash(model_path)
        return f"local-captioner-{base}-{suffix}"
