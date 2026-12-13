# Developer tool contracts

The [tool index](../../tools/README.md) owns the complete entrypoint/helper,
consumer, CLI, dependency, platform, mutation and verification inventory. Tools
use an existing project interpreter; help and audit commands never install a
runtime. Windows and WSL have separate environments. Calling a Windows source
file from WSL does not qualify the other checkout or its model runtime.

## REST API examples (`tools/api_examples.py`)

Run the app with `--backend-only` or the full server (`--api` enables OpenAI `/v1`
routes). The Python helper in `tools/api_examples.py` sends HTTP requests directly
to `/api/v1/gallery`, `/api/v1/chat/completions`, and `/v1/images/generations`
with optional `RF_SESSION_TOKEN` / `RF_API_KEY` header authentication (`X-RF-Token`):

```powershell
venv/Scripts/python.exe tools/api_examples.py search "all: mountains" --max-results 5 --base-url http://127.0.0.1:7860
venv/Scripts/python.exe tools/api_examples.py llama 'Reply with "hello"' --base-url http://127.0.0.1:7860
venv/Scripts/python.exe tools/api_examples.py image "A small robot tending a garden" --base-url http://127.0.0.1:7860
```

Inspect `--help` without contacting a server:

```sh
RF_PYTHON=/absolute/path/to/venv/bin/python sh tools/api_llama.sh --help
RF_PYTHON=/absolute/path/to/venv/bin/python sh tools/api_search.sh 'all: blue sky' --max-results 5
```

For authenticated servers, set `RF_SESSION_TOKEN` or `RF_API_KEY` in the caller's
environment; never put credentials in URLs or command arguments. Guest mode does not
expose owner endpoints.

`search` prints `/api/v1/media/file?path=...` URLs for matching gallery images;
`llama` prints the assistant reply string; `image` triggers image generation and
prints the returned URL(s). `--timeout` bounds the HTTP request wait (default 300 s).

## ComfyUI template data

`update_template_classes.py` regenerates `resources/comfy_template_classes.json`, the
map from each official image template to the ComfyUI model class of its model file.
It reads the safetensors header of every template's model with two HTTP range
requests (no weights) and classifies it with the pinned ComfyUI's detector on the
CPU. The app rebuilds the same map into `cache/native-snapshots/` by itself at
backend start after a ComfyUI or template update; run the tool to refresh the
bundled copy before a release.

## Model registry

`split_model_registry.py` with no `--source` verifies the bundled model registry
(`resources/model_metadata`) against its source digest without writing. `--source`
writes split data to the chosen destination and belongs to the model-data owner.

## Checks and distribution

- `check_cpu.py` runs the smoke tests with private data and no GPU access.
- `check_translations.py` checks UI text extraction and the shipped catalogues.
- `check_wheels.py` checks every pinned package publishes a wheel for each
  supported Python on Windows x64 and manylinux x86_64.
- `format_code.py --check` checks Ruff and Prettier formatting.

Source archives (`build_source_archive.py`) use committed Git blobs: tracked tools,
resources, docs, translations and small model placement markers; never weights,
environments, settings or private files. `build_windows_portable.py` builds the
Windows portable ZIP. See [development](../development.md) for the checks to run
before publishing.
