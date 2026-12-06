<p align="center">
  <img src=".github/assets/hero.svg" alt="RuinedFooocus: local image generation, editing and Chat on your own GPU" width="880" />
</p>

# RuinedFooocus

RuinedFooocus is a local web app for making and editing images, with an optional
local Chat. You pick a model, write a prompt and press **Generate**. Images are
made on your own GPU by a pinned [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
backend, and Chat runs GGUF models on [llama.cpp](https://github.com/ggml-org/llama.cpp).
Everything runs on your machine, and your prompts stay there.

The current stable release is **06.12.2026** on the `main` branch; see the
[update log](update_log.md). RuinedFooocus-Next is a fork of
[runew0lf/RuinedFooocus](https://github.com/runew0lf/RuinedFooocus), which builds on
[Fooocus](https://github.com/lllyasviel/Fooocus).

- [What you get](#what-you-get)
- [Quick start](#quick-start)
- [Hardware](#hardware)
- [Models](#models)
- [Launch options](#launch-options)
- [Local API and MCP](#local-api-and-mcp)
- [Your data](#your-data)
- [How it works](#how-it-works)
- [Documentation](#documentation)
- [Development](#development)
- [Credits and license](#credits-and-license)

## What you get

<p align="center">
  <img src=".github/assets/workspace.svg" alt="Create, Editor, Gallery, Models, Chat and Settings" width="880" />
</p>

- **Create**: prompt, model and size, then Generate. Styles, LoRAs and
  embeddings, image prompts and other Power-ups, and a 2× or 4× upscale switch
  that shows the final size before you start. One Button Prompt and wildcards
  write random prompts without an LLM.
- **Editor**: inpaint a brushed or detected area, remove or replace the
  background, compose a subject onto a new background, paint and crop on layers,
  resize with AMD FSR, make depth maps and use them as guides. Each step is
  recorded and **Undo** takes it back.
- **Gallery**: every image with the settings that made it. Search it, reuse the
  settings, or open the image in the Editor.
- **Models**: your installed checkpoints, LoRAs and embeddings, plus a download
  catalogue with previews, licenses and the text encoders and VAE each model needs.
  Drop a file into `models/inbox` and it is sorted into the right folder.
- **Chat**: local assistants with vision, file attachments and optional image
  actions. The same model can rewrite your prompts for Create.
- **Settings**: profiles, themes, interface languages, image and Chat runtimes,
  local connections and maintenance, all searchable.

## Quick start

**Windows, nothing else to install:** download
`RuinedFooocus-<version>-windows-portable.zip` from the
[latest release](https://github.com/johnmart19/RuinedFooocus-Next/releases/latest),
extract it and start `RuinedFooocus.bat`. It carries its own Python; the first
start installs the image runtime for your NVIDIA, AMD or Intel GPU (or CPU) into
that folder, which downloads several GB. A current GPU driver is still required.

**From source** (Windows, Linux and WSL), you need [Git](https://git-scm.com/) and
Python **3.11–3.14** (3.13 is a good
choice for a new install; Python 3.10 still works but is deprecated).

```sh
git clone https://github.com/johnmart19/RuinedFooocus-Next.git RuinedFooocus
cd RuinedFooocus
```

Then start it:

| System        | Command              |
| ------------- | -------------------- |
| Windows       | `RuinedFooocus.bat`  |
| Linux and WSL | `./RuinedFooocus.sh` |

The launcher creates a `venv`, installs the PyTorch build for your GPU and opens
the app in your browser. The first install downloads several GB. To use another
interpreter, set `PYTHON` or activate a virtual environment first; on apt-based
Linux the launcher can install missing Python, venv and OpenMP packages for you.

Your first image:

1. Open **Models**, pick an installed checkpoint or download the default SDXL
   model (nothing downloads until you ask).
2. In **Create**, write a prompt under the preview and select **Generate**.
3. The result and its settings appear in **Gallery**.

For Chat, open **Chat**, **Download** the default
[LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (about 1.1 GB) and
**Load** it.

Source updates are off by default. To update on every start, turn on
**Automatically update RuinedFooocus** under Settings → Profiles & storage →
Startup preferences and save the profile; otherwise run `git pull` yourself.

## Hardware

<p align="center">
  <img src=".github/assets/runtimes.svg" alt="NVIDIA CUDA, AMD ROCm 10.2, Intel XPU and CPU, with the image and Chat runtime each uses" width="880" />
</p>

The launcher chooses the newest build your driver and Python support. If no GPU
can be used, it starts on CPU and tells you which feature fell back and why.

- **NVIDIA**: modern cards get CUDA 13.x. Use `--legacy` for Maxwell and Pascal
  (CUDA 12.6/12.4), and `--cuda-nightly` for nightly wheels.
- **AMD**: ROCm 10.2 with Torch 2.15 on Windows, Linux and WSL; Instinct
  accelerators on Linux. Windows needs AMD Software 26.11.2 or newer.
  `--rocm10` installs or repairs it.
- **Intel**: Arc and Core Ultra GPUs use the official XPU wheels; Chat can use
  the SYCL build of llama.cpp.
- **CPU**: works everywhere, slowly. Use `--cpu` to choose it explicitly.

Exact versions, platform limits and troubleshooting are in the
[runtime guide](docs/runtime-and-troubleshooting.md).

## Models

<p align="center">
  <img src=".github/assets/models.svg" alt="Supported image model families and Chat models" width="880" />
</p>

Checkpoints can be Safetensors or GGUF, including UNet-only files. ComfyUI
detects each model's configuration, and **Models** shows which text encoders and
VAE it still needs, with their sizes, before anything downloads. Checkpoint tools
check a file for damage, write a smaller FP16 copy, or write an INT8 copy of a
transformer model for faster GPU kernels, always keeping the original.

Folders and download sources are described in [model folders](docs/model-folders.md).

## Launch options

Pass these to the launcher, for example `RuinedFooocus.bat --listen --auth me/secret`.

| Option                                 | What it does                                                      |
| -------------------------------------- | ----------------------------------------------------------------- |
| `--listen` with `--auth user/password` | Open the UI to your network; a login is required.                 |
| `--port N`                             | Use another port.                                                 |
| `--nobrowser`                          | Don't open a browser tab.                                         |
| `--settings NAME`                      | Start with a saved settings profile.                              |
| `--language CODE`                      | Choose the interface language for this run.                       |
| `--offline`                            | No update checks or downloads; use what is installed.             |
| `--skip-dependency-install`            | Use the installed packages as they are.                           |
| `--cpu`, `--legacy`, `--rocm10`        | Choose or repair the compute runtime (see [Hardware](#hardware)). |
| `--api`, `--mcp`                       | Start the local API or MCP server (see below).                    |
| `--guest`                              | A generation-only server without the Gallery, settings or Chat.   |

[Settings, profiles and launch options](docs/settings.md) lists the rest.

## Local API and MCP

`--api` adds an OpenAI-compatible API for Chat and images, plus an OpenAPI image
tool. `--mcp` starts an MCP server that agents can connect to over Streamable
HTTP. **Settings → Connections** shows the base URL, the model IDs and
copyable examples. Set `--api-key` (or `RF_API_KEY`) whenever the API listens
beyond localhost.

## Your data

- Weights live in `models/`, images in `outputs/`, and profiles in `settings/`.
  Set `RF_DATA_DIR` to keep all of them in another folder.
- Prompts are saved only in each image's own metadata and in the disposable
  cache. They are not written to your profile and not sent anywhere.
- Updates keep your weights, outputs, settings and custom presets.

The [user guide](docs/user-guide.md#what-is-stored-and-where) lists what each
folder holds.

## How it works

<p align="center">
  <img src=".github/assets/architecture.svg" alt="Launcher and bootstrap, then the web UI, API and MCP share one worker that drives ComfyUI, llama.cpp, ONNX Runtime and stable-diffusion.cpp" width="880" />
</p>

The launcher prepares Python and installs pinned, hash-checked packages. The web
UI, the API and MCP all hand work to one worker, which owns GPU memory and model
loading. It drives the native runtimes directly: a pinned ComfyUI revision for
images, llama.cpp for Chat, ONNX Runtime for background removal, and
optionally [stable-diffusion.cpp](docs/integrations/sdcpp.md).

## Documentation

| Topic                                     | Guide                                                           |
| ----------------------------------------- | --------------------------------------------------------------- |
| Creating, editing, Gallery and Chat       | [User guide](docs/user-guide.md)                                |
| Installing, GPU runtimes, troubleshooting | [Runtime guide](docs/runtime-and-troubleshooting.md)            |
| Settings, profiles and launch options     | [Settings](docs/settings.md)                                    |
| Where model files go                      | [Model folders](docs/model-folders.md)                          |
| Chat assistants                           | [Chat assistants](docs/chat-assistants.md)                      |
| Themes and languages                      | [Themes](docs/themes.md) · [Localization](docs/localization.md) |
| One Button lists, presets and wildcards   | [Prompt data](docs/prompt-data.md)                              |
| Moving from an older install              | [Legacy migration](docs/legacy-migration.md)                    |
| Everything else                           | [Documentation index](docs/README.md)                           |

Changes are listed in the [update log](update_log.md).

## Development

Read [development and validation](docs/development.md) and the
[architecture](docs/architecture.md) before changing code. Checks run on CPU with
private test data, using the checkout's interpreter (`venv/Scripts/python.exe` on
Windows, `venv/bin/python` on Linux):

```sh
venv/Scripts/python.exe tools/check_cpu.py test_<feature>.py
```

Dependabot proposes dependency updates per supported Python version; see
[dependency updates](docs/integrations/dependency-updates.md).

## Credits and license

Built on [Fooocus](https://github.com/lllyasviel/Fooocus),
[RuinedFooocus](https://github.com/runew0lf/RuinedFooocus),
[ComfyUI](https://github.com/comfyanonymous/ComfyUI),
[llama.cpp](https://github.com/ggml-org/llama.cpp),
[AUTOMATIC1111](https://github.com/AUTOMATIC1111/stable-diffusion-webui),
[MoonRide](https://github.com/MoonRide303/) and
[One Button Prompt](https://github.com/AIrjen/OneButtonPrompt).
Join the [Discord support server](https://discord.gg/CvpAFya9Rr).

RuinedFooocus is licensed under the [GNU GPL v3](LICENSE). Model weights keep
their publishers' licenses, shown in **Models** for each download.
