<p align="center">
  <img src=".github/assets/hero.svg" alt="RuinedFooocus: local image generation, editing and Chat on your own GPU" width="880" />
</p>

# RuinedFooocus

RuinedFooocus is a local desktop app for making and editing images, video, 3D
models and audio, with an optional local Chat. You pick a model, write a prompt and press **Generate**. Images are
made on your own GPU by [ComfyUI](https://github.com/comfyanonymous/ComfyUI), using
ComfyUI's own official workflow for each model, so new models and their options
arrive with ComfyUI updates. Chat runs GGUF models on
[llama.cpp](https://github.com/ggml-org/llama.cpp). Everything runs on your machine,
and your prompts stay there.

This is the `tauri` branch: a Tauri desktop app with a React interface over a FastAPI
backend. The current release is **28.12.2026** (desktop app 2.5.0);
see the [update log](update_log.md). Development status and
open work are in [desktop app status](docs/tauri-migration.md). RuinedFooocus-Next is a fork of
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
  <img src=".github/assets/workspace.svg" alt="The desktop app: Images, Video, 3D and Audio workspaces, Gallery, Models, Chat and Settings in one window" width="880" />
</p>

- **Images, Video, 3D and Audio**: one workspace each, with a tab that makes new results
  and a tab that edits them. Write a prompt, pick a model and Generate. Each model runs its official
  ComfyUI workflow with that workflow's own sizes, steps, options, and input image,
  video or audio; **Automatic** picks the workflow for your inputs and says what is
  missing when none fits. Crop regions, box layouts, tone curves and palettes have
  large visual editors with zoom. 256 styles with preview pictures, embeddings, reference
  images, ControlNet and image to image, and automatic upscaling. **Hires Fix** makes clean
  pictures up to 4096×3072, also in Turbo mode.
  **Image to prompt** describes a picture for the model you choose. One Button Prompt
  and wildcards write random prompts without an LLM. The **Queue** shows every running
  and waiting job with its preview.
- **LoRAs**: RF reads each maker's trigger words, outfits and recommended strength from
  Civitai and keeps the character's hair, eyes, ears and accessories in any clothes you ask
  for. Put several characters in one picture, each on its own side with its own text, or
  change a LoRA's strength while the picture is made (**Scheduled LoRA**).
- **3D characters**: give Pixal3D a drawing or photo of a character. RF turns a drawing into a
  figurine first and paints the finished model in the picture's colours. On request it draws
  the back and the side to match before it builds. A picture that shows
  all sides works too: RF finds the front, side and back. **3D quality** sets the detail, and **Redraw the
  face** repairs smeared eyes.
- **Edit & Inpaint** for images, and **Edit** tabs for video, 3D and audio: run any ComfyUI workflow on the current image (edit, inpaint with a
  painted mask, style reference, ControlNet, relight, upscale, background removal,
  depth...), plus RF's own tools: use a cutout as the mask, compose onto a new
  background, paint on the picture, crop and resize, RGB curves and WeVisOne object detection/matting. Each
  step is kept: **Undo** takes it back, a click on a step returns to it. Videos, audio and 3D models open with
  every ComfyUI workflow that takes them: video upscale, frame interpolation, video
  depth and inpainting, audio editing, music cover, 3D texturing.
- **3D mesh tools**: optimize a 3D result into a lighter mesh with its colours,
  materials and detail baked on (normal map, ambient occlusion), new UVs and studio
  renders on the GPU with ComfyUI's mesh nodes; inspect it and export STEP (CAD) or
  3MF (3D printing) with [Sculta](https://github.com/wrong-nebula/sculta), a 5 MB CPU
  mesh engine installed from **Settings → Hardware & Runtime**.
- **Audio**: ComfyUI's music and audio workflows, plus text to speech with
  [audio.cpp](https://github.com/0xShug0/audio.cpp) (Kokoro, Qwen3-TTS and dozens
  more), installed from **Models → Download → Audio → audio.cpp**.
- **Gallery**: images, videos, audio (waveform player) and 3D models (meshes and
  Gaussian splats in an orbit viewer) with the settings that made them. Filter by
  All, Images, Videos, 3D or Music & audio, search them, reuse the settings, or open
  any of them in the Editor. Double-click a result for a large viewer with the rest
  in a strip below, and full screen.
- **Models**: **Installed** and **Download**, each with Images, Video, 3D, Audio and Chat.
  **Recommended** lists the tasks ComfyUI's workflows cover with the models that can do
  them and their size; Civitai and Hugging Face are searched too. **Compare on this PC**
  shows the speed, GPU memory and pictures of two models side by side. Downloads land in
  `models/<images|video|audio|3d>/<type>`. Drop any file into `models/autodetect`
  and it is moved to the right folder, recognised by its weights even when renamed.
  **Settings → Model Library** lists every file with what it belongs to, and its cleanup
  can be undone.
- **Chat**: local assistants with vision, file attachments and Markdown replies, by
  text or by voice. Chat can make and edit pictures and make video, 3D and audio, look at
  the result and try again. Conversations are kept, long ones are summarised to fit the
  model, and memory notes carry over. The same model can rewrite your prompts for
  Generate.
- **Settings**: profiles, themes, interface languages, image and Chat runtimes,
  **API & Security** (API, MCP, network access, accounts and keys), Civitai API key
  and Hugging Face token for gated models, and maintenance, all searchable.

## Quick start

Downloads are on the
[latest release](https://github.com/johnmart19/RuinedFooocus-Next/releases/latest):

- **Windows, nothing else to install:** `RuinedFooocus-<version>-windows-portable.zip`.
  Extract it and start `RuinedFooocus.exe`. (`RuinedFooocus.bat` opens RF in your
  browser instead; that needs [Node.js](https://nodejs.org) 22 or newer.)
  It carries its own Python; the first start installs the image runtime for your
  NVIDIA, AMD or Intel GPU (or CPU) into that folder, which downloads several GB.
- **Windows installer** (`.msi` or `-setup.exe`) and **Linux packages** (`.deb`,
  `.rpm`, AppImage) carry the whole app: the first start copies it to your user
  folder and installs the GPU runtime there, which downloads several GB. Windows
  brings its own Python; on Linux the package installs `python3`, `python3-venv` and the C
  compiler some GPU kernels need.

A current GPU driver is required either way.

**From source** (Windows, Linux and WSL), you need [Git](https://git-scm.com/),
Python **3.11–3.14** (3.15 has no packages yet; 3.13 is a good
choice for a new install; Python 3.10 still works but is deprecated) and, for the
browser interface, [Node.js](https://nodejs.org) 22 or newer: the first start builds
the interface with it. On Windows, `install_prerequisites.bat` checks for them and
offers to install each missing one with winget; `install_prerequisites.bat desktop`
adds Rust and the Visual Studio C++ Build Tools that `build_desktop.bat` needs.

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
the interface in your browser. For the desktop window, install it from the
release, or build the installers yourself with `build_desktop.bat` (Windows) or
`./build_desktop.sh` (Linux) into `dist/` (needs Node.js, Rust and Git, and on
Windows the Visual Studio C++ Build Tools; see
[development](docs/development.md#building-the-desktop-app-locally)). The first install downloads several GB. To use another
interpreter, set `PYTHON` or activate a virtual environment first; on apt-based
Linux the launcher can install missing Python, venv and OpenMP packages for you. On
WSL with an AMD GPU, the first start asks whether to install ROCm (AMD's technical
preview under WSL); answer `y` and later starts remember it. `--rocm10` chooses it
without asking and reinstalls it each time it is given.

Your first image:

1. In **Images**, write a prompt under the preview and select **Generate**. The
   default model, Anima, shows as "(not installed)", with a note under it of what
   the first Generate downloads (four files, about 5.4 GB) and the GPU memory it
   needs. Generate shows the progress,
   then makes the image. To pick another model first, open **Models → Download**.
2. The result and its settings appear in **Gallery**.

For Chat, open **Chat**, choose a model above the conversation and click **Download & Load**. A small one to
start with is RF's default, LFM3 1.7B trained for RF's own tools
([LFM3 1.7B for RuinedFooocus](https://huggingface.co/johnmart19/LFM3-1.7B-RuinedFooocus-GGUF), about 1.1 GB): it chooses
the right tool in 87 % of our test requests instead of 63 %. [An uncensored build](https://huggingface.co/AtomicChat/LFM3-1.7B-Uncensored-GGUF)
and [the original from LiquidAI](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) are in the list too. Then send a message; the model loads by itself.

Source updates are off by default. To update on every start, turn on
**Automatically update RuinedFooocus** under Settings → Connections & Keys →
Startup; otherwise run `git pull` yourself.

## Hardware

<p align="center">
  <img src=".github/assets/runtimes.svg" alt="NVIDIA CUDA, AMD ROCm 10.2, Intel XPU and CPU, with the image and Chat runtime each uses" width="880" />
</p>

The launcher chooses the newest build your driver and Python support. If no GPU
can be used, it starts on CPU and tells you which feature fell back and why.

- **NVIDIA**: the launcher picks CUDA 13.x for modern cards and CUDA 12.6/12.4 for
  Maxwell and Pascal by itself.
- **AMD**: ROCm 10.2 with Torch 2.15 on Windows, Linux and WSL; Instinct
  accelerators on Linux. Windows needs Windows 11 25H2 and AMD Software 26.11.2 or newer.
  AMD tests RX 7000 and 9000 cards; on RX 5000 and 6000 the launcher installs ROCm, checks
  that it works and uses the CPU if it does not. Under WSL,
  ROCm is AMD's technical preview, so the first start asks before installing it.
- **Intel**: Arc and Core Ultra GPUs use the official XPU wheels; Chat can use
  the SYCL build of llama.cpp.
- **CPU**: used when no supported GPU is found, slowly. Choose it any time with
  **Use CPU for everything** in **Settings → Hardware & Runtime**.

Switch or repair runtimes in **Settings → Hardware & Runtime**.

Exact versions, platform limits and troubleshooting are in the
[runtime guide](docs/runtime-and-troubleshooting.md).

## Models

<p align="center">
  <img src=".github/assets/models.svg" alt="Models by medium: images, video, 3D and audio from ComfyUI's workflows and audio.cpp; Chat on llama.cpp" width="880" />
</p>

ComfyUI's workflow index decides which image, video, 3D and audio models RF offers,
which files each needs and which `models/<medium>` folder they go to; speech and
more audio come from audio.cpp, Chat from GGUF models on llama.cpp. Checkpoints can
be Safetensors or GGUF, including UNet-only files. ComfyUI detects each model's
configuration and RF runs it on ComfyUI's official workflow for that kind of model; a model ComfyUI has no workflow for (such as SD 1.5) is not
offered. **Models** shows which text encoders and VAE a model still needs, with their
sizes, before anything downloads. See [ComfyUI-native design](docs/comfyui-native-design.md).

Folders and download sources are described in [model folders](docs/model-folders.md).

## Launch options

Most people never need these: **Settings → API & Security** turns on the API, MCP
and network access, and manages accounts. Pass options to the launcher, for
example `RuinedFooocus.bat --port 7861`.

| Option                                 | What it does                                                      |
| -------------------------------------- | ----------------------------------------------------------------- |
| `--listen` with `--auth user/password` | Open the UI to your network for this run, with a one-off login.   |
| `--port N`                             | Use another port.                                                 |
| `--nobrowser`                          | Don't open a browser tab.                                         |
| `--settings NAME`                      | Start with a saved settings profile.                              |
| `--language CODE`                      | Language of the server's messages.                                |
| `--offline`                            | No update checks or downloads; use what is installed.             |
| `--skip-dependency-install`            | Use the installed packages as they are.                           |
| `--cpu`, `--legacy`, `--rocm10`        | Choose or repair the compute runtime (see [Hardware](#hardware)). |
| `--api`, `--mcp`                       | Start the local API or MCP server (see below).                    |
| `--guest`                              | A generation-only server without the Gallery, settings or Chat.   |

[Settings, profiles and launch options](docs/settings.md#launch-options) lists the rest.

## Local API and MCP

**Settings → API & Security** switches on an OpenAI-compatible API for Chat and
images (`/v1`) and an MCP server (`/mcp`) that assistants such as Claude Desktop
can use as a tool: it lists the installed models, makes and edits images, upscales and
reviews them, and makes videos, 3D models, music and speech, with the same tools Chat's
model uses. Without a key only this computer can use them; create an API key there for
each program on another computer. The same page opens RF to your network,
adds owner and guest accounts, and shows who is connected, with buttons to sign
them out or block their address. `--api`, `--mcp` and `--api-key` still work
for a single run. [API, MCP and Chat tools](docs/api-and-mcp.md) is the reference
for agents and programs: every tool, its inputs, limits and token cost.

## Your data

- Weights live in `models/`, one folder per medium (`images`, `video`, `audio`,
  `3d`) plus `chat`; results go to `outputs/` and profiles to `settings/`.
  Set `RF_DATA_DIR` to keep all of them in another folder.
- Prompts are saved only in each image's own metadata and in the disposable
  cache. They are not written to your profile and not sent anywhere.
- Updates keep your weights, outputs, settings and custom presets.

The [user guide](docs/user-guide.md#what-is-stored-and-where) lists what each
folder holds.

## How it works

<p align="center">
  <img src=".github/assets/architecture.svg" alt="Launcher and bootstrap, then the desktop app, API and MCP share one worker that drives ComfyUI and llama.cpp" width="880" />
</p>

The launcher prepares Python and installs pinned, hash-checked packages. The desktop app, the
API and MCP all hand work to one worker, which owns GPU memory and model loading.

## Documentation

| Topic                                     | Guide                                                           |
| ----------------------------------------- | --------------------------------------------------------------- |
| Creating, editing, Gallery and Chat       | [User guide](docs/user-guide.md)                                |
| Turning a picture into a prompt           | [Image to prompt](docs/image-to-prompt.md)                      |
| Installing, GPU runtimes, troubleshooting | [Runtime guide](docs/runtime-and-troubleshooting.md)            |
| Settings, profiles and launch options     | [Settings](docs/settings.md)                                    |
| Where model files go                      | [Model folders](docs/model-folders.md)                          |
| API, MCP and Chat tools                   | [API, MCP and Chat tools](docs/api-and-mcp.md)                  |
| Chat assistants                           | [Chat assistants](docs/chat-assistants.md)                      |
| Themes and languages                      | [Themes](docs/themes.md) · [Localization](docs/localization.md) |
| One Button lists, presets and wildcards   | [Prompt data](docs/prompt-data.md)                              |
| How models run on ComfyUI workflows       | [ComfyUI-native design](docs/comfyui-native-design.md)          |
| Development status and open work          | [Desktop app status](docs/tauri-migration.md)                   |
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
