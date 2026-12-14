# Desktop app status and open work

This is the engineering handoff for the **`tauri` branch** of
`https://github.com/johnmart19/RuinedFooocus-Next`: what the app is, what has been
verified, what is still open, and the rules for working on it. `main` is the older
Gradio-based app and is not developed here.

## What the app is

- **Desktop shell:** Tauri v2 (`frontend/src-tauri/`). It starts the Python backend
  (`launch.py --backend-only`), shows its log while starting, and offers **Restart
  backend**, **Repair and restart** (`launch.py --repair`), **Choose RuinedFooocus
  folder** and **Connect to remote backend**. `RF_BACKEND_ARGS` adds launch options;
  `RF_BACKEND_URL` attaches to a running backend.
- **UI:** React 19, TypeScript 7, Vite 8, Tailwind CSS 4, Zustand 5 (`frontend/src/`).
  Pages: Create, Editor, Gallery, Models, Chat, Settings. Every size is in `rem`; the
  root size grows with wide windows and follows **Settings → Appearance & Language →
  Text scale**.
- **Backend:** FastAPI + WebSocket (`ruinedfooocus/server/`), REST under `/api/v1/*`,
  live job and download events on `/api/v1/ws`, OpenAI-compatible `/v1/*` with `--api`.
- **Image generation:** ComfyUI only, through ComfyUI's official workflow templates
  (255 templates mapped in `resources/comfy_template_classes.json`).
  Families, sizes, sampling, tasks, model files and options all come from ComfyUI and
  update with it. See [ComfyUI-native design](comfyui-native-design.md).
- **Chat:** llama.cpp (or xllamacpp) with GGUF models; replies render as Markdown.
- **Pins:** ComfyUI v0.48.2 (`d17e3b67206f516a278a7b4b22bd312cdb0ec2ca`) and
  ComfyUI-GGUF `81f36548bb`, recorded in `ruinedfooocus/app/bootstrap.py`; the update
  channel in Settings can move them.

## Source map

| Path                                                   | Responsibility                                                                                                                       |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| `ruinedfooocus/server/routes/generation.py`            | Create jobs, model config (template options, sizes, sampling, layered), replay, PNG presets, defaults                                |
| `ruinedfooocus/server/routes/editor.py`                | Editor sessions, ComfyUI workflow list (`/workflows`) and runs, masks, image tools, guided workflows                                 |
| `ruinedfooocus/server/routes/models.py`                | Installed models, components, `/tasks` (By task browser), catalogue, Civitai/HF popular feeds, downloads, checkpoint inspect/convert |
| `ruinedfooocus/server/routes/chat.py`                  | Chat models and projectors, assistants, completions, document attachments                                                            |
| `ruinedfooocus/server/routes/settings.py`              | Profiles, paths, compute choices, Civitai API key                                                                                    |
| `ruinedfooocus/server/routes/system.py`                | Health, bootstrap, hardware matrix and installs, maintenance                                                                         |
| `ruinedfooocus/features/generation/comfy_templates.py` | Choosing, binding and running ComfyUI templates (Create and Editor)                                                                  |
| `ruinedfooocus/backends/comfy/template_classes.py`     | Template → ComfyUI model class map, rebuilt at backend start after an update                                                         |
| `ruinedfooocus/core/media_files.py`                    | Video (audio, 3D) result files: kind, size, poster frame, settings sidecar                                                           |
| `ruinedfooocus/features/models/model_tasks.py`         | Tasks and models for Models → By task                                                                                                |
| `ruinedfooocus/packaging/package_plan.py`              | Package installs; `pip check` scoped to RF's own packages                                                                            |
| `frontend/src/pages/*.tsx`                             | The six pages                                                                                                                        |
| `frontend/src/components/editor/WorkflowPanel.tsx`     | Editor's ComfyUI workflow picker, options, mask and extra-image slots                                                                |
| `frontend/src/components/models/TaskBrowser.tsx`       | Models → By task                                                                                                                     |
| `frontend/src/components/chat/ChatMarkdown.tsx`        | Sanitised Markdown for Chat replies                                                                                                  |

## Verified

On an RX 7900 XTX (ROCm, Windows) with an isolated settings profile:

- **Create:** Anima, SDXL, Qwen Image, Ideogram 4.6, Krea 2 and Qwen Image 2.1 (GGUF)
  generate through their templates with each workflow's own sampling; Hires fix,
  ControlNet, PhotoMaker/Redux reference adapters, Scheduled LoRA keyframes
  (verified live on ROCm with `anima-base-v1.0.safetensors` +
  `anima-turbo-lora-v0.2.safetensors` in `keyframes` mode: 55.17 s cold for 8 steps at
  1024×1024, +251.6 MB shared-memory delta, PNG replay restores `lora_hook_mode` and
  `lora_hook_model`), local SDXL YAML checkpoint recipes, per-embedding Positive/Negative
  targets, automatic upscale (`Upscale target`: `Generated image` / `Input image only`),
  saved PNG settings, Reuse setup, prompt tools.
- **Editor, ComfyUI workflow action & still tools:** Anima LLLite inpainting (only the painted area
  changes), Qwen Image InstantX inpainting (result kept at the source size), Qwen Image
  Edit 2511 with two images, BiRefNet and BiRefNet v2 background removal, Depth Anything
  3, SAM 3 segmentation (follows the typed prompt), interpolation upscale (no download),
  Krea 2 style reference, Qwen Image 2.1 edit, SDXL base inpainting through the Inpaint
  action (change stays inside the mask), RGB curves (`Editor → Adjust image`), and
  WeVisOne detection/matting (`Editor → Image action`). Mask painting works from the UI.
  Inpaint, Outpaint and Edit are one-click actions that run the model's own ComfyUI
  workflow; they stay alongside **ComfyUI workflow**.
- **Qwen Image Layered (Q5 GGUF):** splits a source image into ordered transparent layers
  at the official workflow's size (longest side 640 px, source aspect kept): 20 steps at
  ~11.4 s/step, ~250 s per run, no shared-memory spill. A text-only request asks for the
  image to split.
- **More workflows:** SeedVR2 3B upscale (512 → 2048 px, ~100 s including its first-run
  download; Editor tool workflows fetch their files when they first run), SenseNova U1.6
  text-to-image with its prompt enhancer (~90 s). Workflows with a prompt enhancer get
  the prompt in their user-prompt field, never the enhancer's system prompt.
- **Windows portable ZIP:** built with `tools/build_windows_portable.py` (bundles
  `RuinedFooocus.exe`, leaves out `tests`, `tools` and `.github`); extracted and started
  with its bundled Python it installs the ROCm runtime for gfx1100 and reaches ready in
  ~7.5 minutes on first start.
- **Recovery from an interrupted install:** with `packaging`, Pillow and PyYAML files
  zero-filled and a half-removed `~` folder left (as a power cut during an install
  does), a normal start of the portable finds the three damaged packages, reinstalls
  them and reaches ready in ~285 s; `--repair` runs the same check first.
- **Narrow windows:** at 820 px wide the Create and Editor panels take the lower half and
  scroll, keeping preview, prompt and Generate visible; no page overflows sideways.
- **Models:** By task browser (live verified `Text to Image`, `Image Edit`, linked-canvas
  templates fixed), catalogue downloads with progress and cancel, live popular feeds
  (ComfyUI Templates 100 items, Civitai 95 items, Hugging Face 60 items returning HTTP 200),
  Civitai downloads that need login (with an API key), checkpoint inspect &
  quantization/FP16/BF16 conversion drawer.
- **Chat:** GPT-OSS 20B and LFM3 load on send and stream; `LFM3` text reply (`15.85 s`)
  and `SmolVLM2-256M` Vision LLM fallback (`0.42 s`, `+27 MB` shared memory) verified live
  on GPU against a generated PNG; Markdown tables, lists, code and `<br>` render;
  attachments are cited by their file names; vision questions work with built-in GGUF
  vision projectors or fallback Vision LLMs / Florence-2 / BLIP / tagger captioners,
  plus Latest generated / Gallery image attachment, **Auto images** generation, and
  Create prompt proposals; Settings **Local Chat Runtime** exposes **Refresh chat runtime**,
  **Reasoning defaults** (synced to Chat), **Chat model diagnostics**, and **Documents and
  RAG** settings.
- **Desktop shell:** starts its own backend, restarts, stops on close; MSI and NSIS
  builds (`npx tauri build`), and Windows portable ZIP (`tools/build_windows_portable.py`,
  bundling `RuinedFooocus.exe` when built); no CSP violations.
- **Startup install:** old packages (Gradio, `spandrel_extra_arches`) are removed at
  startup; a full start with dependency installation reaches ready.
- **Media inputs (`LoadImage`, `LoadVideo`, `LoadAudio`):** ComfyUI templates taking
  up to one image, video (`LoadVideo.file`), and/or audio (`LoadAudio.audio`) input
  are admitted, uploaded through `/api/v1/media/upload`, staged into ComfyUI's input
  folder, bound in Create (`VideoPanel`), and restored via sidecar replay. Verified
  live on RX 7900 XTX ROCm GPU with `wan2.1_fun_control_1.3B_bf16.safetensors`
  (`wan2.1_fun_control`: `LoadVideo` + `LoadImage`, 512×512, 17 frames, 10 steps →
  41.66 s, +0.0 MB peak shared memory, `2026-12-14_08-59-44_2953.mp4` playable in
  Gallery) and `ace_step_v1_3.5b.safetensors` (`audio_ace_step_1_m2m_editing`:
  `LoadAudio`, 20 steps → 11.36 s, +1.2 MB shared memory,
  `2026-12-14_08-57-12_6904.flac` with `audio_info` 7.99 s, 44.1 kHz stereo).
- **Audio and 3D:** ComfyUI `Audio templates` (`Music & SFX`, 15 templates) and
  `3D templates` (`3D Model`, 12 templates) are listed in `Models → By task` and
  `Models → ComfyUI Templates`. Verified live on RX 7900 XTX ROCm GPU:
  - Audio T2A (`ace_step_v1_3.5b.safetensors` via
    `audio_ace_step_1_t2a_instrumentals`, 8 s, 20 steps): 14.05 s, +244.6 MB peak
    shared memory, `.mp3` + `.mp3.json` sidecar, waveform playback in
    Gallery.
  - Image-to-3D (`triposplat_fp16.safetensors` via
    `3d_triposplat_image_to_gaussian_splat`, promptless, 15 steps): 109.78 s,
    +242.6 MB peak shared memory, `.spz` (`3d`, 2.99 MB) + turntable `.mp4` (`video`,
    504 KB) + sidecars, Gallery `3D` and `Videos` views (`[data-media-preview="3d"]`
    plus the three.js 3D viewer).
- **Video (Wan 2.2 5B TI2V, `video_wan2_2_5B_ti2v`):** from the desktop UI, text to
  video and image to video (Create's start image), 25 frames at 1280×704, Model
  Defaults: 81 s per clip, sampling 62 s (3.1 s/step) with the model fully in VRAM,
  decoding and loading ~19 s; shared memory peaks 0.25 GB above idle. The clip plays
  in Create and Gallery, and Reuse setup restores model, length, frame rate, size,
  prompt and start image. Decoding runs in tiles after the diffusion model is freed
  (a whole-clip decode paged ~30 GB into shared memory; a tiled decode beside the
  loaded model took 80–140 s).
- **Media in Create, Editor and Gallery (2026-12-14, RX 7900 XTX):** Create shows
  only the panels each kind's template uses (checked in the browser for Image,
  Video, Audio and 3D). ACE Step text to music, 10 s: 13.8 s; the Editor's ACE Step
  audio edit run as shipped on that clip: 6.2 s, same 9.94 s length; TripoSplat
  image to 3D: 88.7 s (`.spz` + turntable video), rendered by the Spark splat
  viewer in Gallery; Wan 2.2 5B text to video, 25 frames at 1280×704: 76.6 s;
  Editor → Depth Anything 3 video depth on a clip, from the UI. Anima and Ideogram
  4.6 still images: 32 s and 44 s. Shared memory stayed within 0.25 GB of idle in
  every run.
- **audio.cpp (2026-12-14):** installed from **Models → audio.cpp** (release
  v0.9.8-mr3-acemusic, Vulkan build, SHA-256 checked; 165 model families listed).
  Kokoro 82M Q8_0 from Create → Audio, voice `bm_george`: 9.7 s including server
  start, no shared-memory growth; Qwen3-ASR 0.6B transcribed the results word for
  word. Reuse setup restores the model, voice and text.
- **Editor video workflows (2026-12-14):** Depth Anything 3 video depth 12 s;
  frame interpolation 25 → 49 frames at 48 fps in 8.6 s (its model downloaded on
  the first run into `models/frame_interpolation`); SDPose pose maps 34 s; Wan 2.1
  Fun Control (reference image + control video, 77 frames at 960×544) 19 min. None
  grew shared memory. VOID video inpainting removed the fox from a 640×352 clip
  cleanly (2.5 min), with a 14 GB spill for ~30 s (see open work).
- **Large edit models & VRAM budget:** DynamicVRAM tracks PyTorch allocations
  (`expandable_segments:False`) with scaled Windows ROCm headroom (`total_vram // 6`,
  capped at 4 GiB). Qwen Image Edit 2511 (19.12 GB + 8.74 GB text encoder + two
  1024×1024 images) evicts the text encoder (0 GB), partial-loads the diffusion model
  (~14.6 GB VRAM + ~4.5 GB pinned RAM), stays under `DXCore` budget through KSampler
  and `VAEDecode`, keeps non-pinned sampling spill to ~0.3 GB, and runs at ~13.9 s/step
  (~81 s for 5 steps cold, ~33 s consecutive 2-step warm run).

## Open work

Ordered by value. Each item names where to start.

1. **Bundled data ComfyUI does not provide:** Chat models (`llm*.json`), RF's curated
   upscaler list (`upscalers.json`; ComfyUI's templates use only RealESRGAN x4) and the
   model registry in `resources/model_metadata`. Image-model classes, sizes, sampling,
   tasks and files come from ComfyUI's templates. The index records a digest per
   metadata shard: after editing a shard, update its digest (`tests/test_model_metadata.py`
   checks them).
2. **Gated templates:** **Settings → Connections & API → Hugging Face token** saves
   a token in the profile's `secrets.json` (sent only to `huggingface.co`) and surfaces a
   direct prompt when a gated download returns 401/403; sibling templates with matching
   ComfyUI model labels supply the class. Live gated downloads (FLUX.2 Klein 9B) remain
   untested until run with a user account that accepted the licence.
3. **Release checks:** install the MSI on another PC and run the portable ZIP on a PC
   without RF's development setup.
4. **audio.cpp beyond text to speech** (no GPU needed to write; one small GPU run
   per task to verify). Its music, sound effect, voice conversion, separation,
   enhancement and speech recognition models install from **Models → audio.cpp**
   but have no Create or Editor controls. Plan:
   - `backends/audiocpp/models.py`: `installed_models(tasks)` registers each
     installed package once per task it supports (id `<package>@<task>`; spec
     `tasks`: `tts`, `music`, `sfx`, `sep`, `vc`, `svc`, `s2s`, `edit`, `asr`...);
     `model_settings` per task (`options.request` of the spec; `lyrics`, `tags`,
     `negative_prompt` multiline).
   - `backends/audiocpp/server.py`: register those ids in `_config`; add
     `run_task(model, request)` for `POST /v1/tasks/run` (`request.text`,
     `request.audio` = server-local WAV path, `request.voice_ref`,
     `request.options`; the response's `result` carries `text`, base64 `audio`,
     `sample_rate`, `channels`, or `artifacts`) and `transcribe(model, wav)` for
     `POST /v1/audio/transcriptions` (JSON with a server-local WAV path; returns
     `text`). Models resample input themselves; RF converts other formats to WAV
     with PyAV first. Server API: `app/server/api.md` in audio.cpp's repository.
   - Create (`features/generation/audiocpp_pipeline.py`, `bootstrap` checkpoint
     list, `/generation/model-config`): add `music` and `sfx` models as
     `audiocpp:<package>@<task>` under Audio; values without `@` stay text to
     speech.
   - Editor (`/api/v1/editor/media-workflows`, `MediaEditor.tsx`): for audio
     sources list the installed `sep`, `vc`/`svc` (needs a reference voice
     upload: add a `media_voice` job field), `s2s` and `edit` packages as
     workflows; `asr` (also for videos' sound) returns text to show in the panel.
     Separation returns several stems: save each as its own result.
5. **Whole-clip VAE passes inside ComfyUI nodes** page into system RAM on Windows
   ROCm, where the driver pages instead of raising the out-of-memory error ComfyUI
   uses to fall back to tiling: SeedVR2 video upscaling (~100 GB of system RAM while
   decoding a 25-frame 1280×704 result, 118 of 128 GB in use) and VOID video
   inpainting (`VOIDInpaintConditioning` encodes the clip whole: 14 GB for ~30 s).
   `vram_budget._cap_allocator` (committed, **not yet verified on the GPU**) caps
   PyTorch's allocator at the VRAM other processes leave free on Windows AMD, so
   such a pass raises out-of-memory and ComfyUI retries it tiled. The one run with
   it (VOID) logged "Ran out of memory when regular VAE encoding, retrying with
   tiled VAE encoding" as intended before the user stopped it. To verify, one at a
   time: VOID and SeedVR2 video on
   `outputs/2026-12-14/fox_small_640.mp4` (shared memory and system RAM must stay
   flat), then Anima, Qwen Image Edit 2511 and Wan 2.2 5B (their partial loads must
   still work). Revert the cap if any of those fail.
6. **Media workflows not yet run here:** RelayVSR video upscale (5 GB), Wan VACE,
   SAM 3D Body, character replacement, and UltraTex (needs the gated FLUX.2 Klein
   9B).
7. **Untested:** NVIDIA CUDA, Intel XPU, runtime install actions
   (`/api/v1/hardware/install`), FLUX.2 Klein 9B (requires a user Hugging Face token
   saved under **Settings → Connections & API → Hugging Face token** with licence
   accepted).

## Rules for working here

- **Isolated testing.** Never open the app in the user's own browser. Start a private
  backend and use an automated/embedded browser:
  ```powershell
  venv\Scripts\python.exe launch.py --backend-only --nobrowser --skip-dependency-install --settings <your-profile> --port 7884
  ```
  Delete your own profile folder afterwards. **Do not delete `settings\audit-claude`**:
  it holds the user's Civitai API key. Never touch `models\`, `outputs\` or other
  profiles beyond what a test needs.
- **GPU etiquette.** Ask before downloads over a few GB and before long GPU runs. No VRAM
  spill into system RAM; check `\GPU Adapter Memory(*)\Shared Usage` when a run is slow.
- **Checks before each commit:** `venv\Scripts\python.exe tools\check_cpu.py` (smoke
  tests, about 30 s), `tools\check_translations.py`, Ruff via `tools\format_code.py
--check`, and in `frontend\`: `npm.cmd run lint`, `npm.cmd run build`, plus
  `cargo check` in `frontend\src-tauri` when the shell changes.
- **Translations:** every new UI string goes into `en.json`, `legacy-keys.json` and all
  15 other locales; keep each `t("…")` on one line so extraction finds it.
- **Commits:** one per feature, pushed to `tauri`, ending with the single trailer
  `Assisted-by: LLM (Coding - <model name>)`. Never force-push.
- **Readme illustrations:** when pages, supported models, tasks, runtimes or the
  architecture change, edit the content in `tools/generate_readme_art.py`, run
  `venv\Scripts\python.exe tools\generate_readme_art.py` and check the five SVGs in
  `.github/assets` render without overlapping text.
- **Dead-code removal:** check for names built at runtime before deleting code that
  looks unused; `depth_utilities._module` imports `utility_<kind>` by a computed name,
  and ComfyUI calls `send_sync`, `queue_updated` and `send_progress_text` on RF's server
  stand-in. Import every module afterwards and run the affected feature.
- **Docs:** describe the current state only (what it is, how to use, test and update
  it), never history. Update the doc for every change.
