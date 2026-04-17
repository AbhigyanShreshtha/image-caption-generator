# Accurate Captions

Small local Python CLI for batch-captioning images from `./input` with a vision-capable GGUF model loaded through Ollama.

## What It Does

- Reads supported images from `./input`
- Detects one local GGUF model in `./models` or uses `--model-path`
- Imports that GGUF into Ollama through a temporary `Modelfile`
- Sends each image to the local Ollama HTTP API for multimodal captioning
- Writes captions next to each image as UTF-8 `.txt` files
- Cleans up the temporary Ollama model when finished unless `--keep-model` is set
- Stops Ollama only if this script started the server itself

Example output mapping:

- `input/1.jpg` -> `input/1.txt`
- `input/example.png` -> `input/example.txt`

## Prerequisites

- Python 3.11+
- Ollama installed and available on your `PATH`
- A vision-capable GGUF model file

Install Ollama with the official installer for your platform, then verify it is available:

```bash
ollama --version
```

## Setup

1. Create a virtual environment if you want one.
2. Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

3. Place a single vision-capable GGUF file in `./models`, for example:

```text
models/my-vision-model.gguf
```

4. Put your images in `./input`.

## Run

Default run:

```bash
python3 -m app.main
```

Explicit model path:

```bash
python3 -m app.main --model-path ./models/my-vision-model.gguf
```

Overwrite existing captions and use dense mode:

```bash
python3 -m app.main --overwrite --mode dense
```

Short captions for only JPG and PNG files:

```bash
python3 -m app.main --mode short --extensions jpg,png
```

CLI options:

- `--input-dir` default `./input`
- `--models-dir` default `./models`
- `--model-path` optional explicit GGUF path
- `--overwrite` replace existing `.txt` captions
- `--mode` one of `short`, `normal`, `dense`
- `--extensions` optional comma-separated filter such as `jpg,png`
- `--keep-model` keep the temporary Ollama model instead of unloading and removing it at the end
- `--verbose` enable debug logging

## Output

Each processed image gets a matching caption file in the same folder:

```text
input/photo.webp -> input/photo.txt
```

The caption is written as UTF-8 text. Existing `.txt` files are skipped by default unless `--overwrite` is passed.

At the end of the run, the CLI prints a summary with:

- images found
- captions written
- skipped
- failures

The process exits non-zero if every attempted caption fails.

## Model Requirements And Limitations

- This workflow expects a local GGUF file.
- The GGUF must be vision-capable. A text-only model will not caption images correctly.
- Safetensors are not directly supported in this implementation.
- If you only have safetensors, convert the model to GGUF first and then pass the GGUF file to this app.
- The app uses conservative prompting and deterministic generation settings to reduce hallucinations, but final caption quality still depends on the model you provide.
- The script processes files one by one to keep memory pressure predictable on machines with limited VRAM.

## Cleanup Behavior

- A temporary Ollama model name is created from the GGUF filename.
- By default, the app asks Ollama to unload the model from memory and then removes the temporary created model.
- If `--keep-model` is set, the temporary model is left installed.
- If the script had to launch `ollama serve` itself, it shuts that server down on exit.
- If Ollama was already running before the script started, the script leaves that server alone.
