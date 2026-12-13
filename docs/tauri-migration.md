# Tauri v2 + FastAPI/WS Migration & Development Progress

This document is the current engineering handoff for the **`tauri` branch** (`https://github.com/johnmart19/RuinedFooocus-Next`). It tracks what is implemented and verified now, the current source map, and what remains to be verified or polished in follow-up chats.

## Current Baseline

- **Branch / Remote**: `tauri` -> `https://github.com/johnmart19/RuinedFooocus-Next`
- **Recent milestone commits on `tauri`**:
  - `8d582af3` — Migrate frontend to Tauri v2 + React and rework FastAPI/WS backend (Gradio UI removed)
  - `216265d4` — Complete full ComfyUI, Editor, Chat, Models, and Settings parity in Tauri UI
  - `ff4c7d25` — Fix sampling choices, online mode, model loading/downloads, llama.cpp chat, and editor options
  - `fc911479` — Fix gallery scanning, artworks serving, GPU backend visibility, and project paths
  - `77d9cff8` — Match original RuinedFooocus UI style, hardware matrix, dark selectors, and preview resilience
- **Pinned native image engine**: ComfyUI v0.48.2 (`d17e3b67206f516a278a7b4b22bd312cdb0ec2ca`, via `ruinedfooocus/app/bootstrap.py`)
- **UI stack**: Tauri v2.13 Rust shell (`frontend/src-tauri/`, Content Security Policy in `tauri.conf.json`), React 19.3, TypeScript 7, Vite 8 (Rolldown), Tailwind CSS 4.3, Zustand 5, lucide-react 1.91; lint with `npm run lint` (oxlint, React hooks rules). Pages load on first use (`React.lazy`).

## Current Architecture Map

### FastAPI + WebSocket Backend (`ruinedfooocus/server/`)

Gradio has been removed from all application source modules (zero `import gradio` / `from gradio` / `gradio_api` outside `ruinedfooocus/backends/vendor/`). All UI, desktop shell, and SPA requests go through `create_server_app` / `run_server`:

| Module | Responsibility |
| --- | --- |
| `ruinedfooocus/server/app.py` | FastAPI app factory, CORS, `PrivateResponses`, SPA serving (`frontend/dist`), WS `/api/v1/ws`, initial background Gallery scan (`rf-gallery-initial-scan`) |
| `ruinedfooocus/server/auth.py` | Owner/session token auth (`X-RF-Token`, Bearer, `token` query param, cookie) and guest-mode enforcement |
| `ruinedfooocus/server/schemas.py` | Pydantic request/response contracts (generation, editor, chat, prompting, downloads, settings, `HardwareTargetRequest`) |
| `ruinedfooocus/server/ws.py` | Per-owner WebSocket broadcast manager (`job.progress`, `job.completed`, `job.failed`, `system.offline_changed`, `download.*`) |
| `ruinedfooocus/server/routes/system.py` | `/health`, `/system/offline`, `/bootstrap`, `/changelog`, `/i18n`, `/hardware` (`_build_support_matrix`, `native_sources`), `/hardware/select`, `/hardware/install`, `/maintenance/*` (`cache-stats`, targeted `clean-cache`, `reinstall-torch`, `unload-models`) |
| `ruinedfooocus/server/routes/media.py` | `/media/file` (allowlisted roots + ComfyUI `comfyui_workflow_templates_media_*/templates` + on-demand thumbnails) and `/media/upload` |
| `ruinedfooocus/server/routes/generation.py` | `/generation/model-config`, `/generation/sampling-override`, `/generation/defaults`, `/generation/replay`, job submission/cancel, preview `is_file()` + cache-busting |
| `ruinedfooocus/server/routes/editor.py` | Editor sessions (`latest`/`gallery`/`upload`), capabilities, paint/crop, inpaint/outpaint/ControlNet/rembg/detect/SAM/depth/SeedVR2/shaders/`image-transform` (FSR resize, straighten)/`image-color`/`image-mask`/compose/image-grid, guided workflows |
| `ruinedfooocus/server/routes/gallery.py` | SQLite gallery indexing & auto-scan (`needs_initial_scan()`), Windows-normalized folder filtering, sorting (`newest`/`oldest`/`name`), metadata extraction, `outputs_root` |
| `ruinedfooocus/server/routes/models.py` | Installed model scanner, checkpoint inspection & component overrides, quantize/FP8/INT8 conversion, ComfyUI/Civitai/HF popular feeds, bundled catalogue, URL & catalogue downloads, artwork preview resolution |
| `ruinedfooocus/server/routes/prompting.py` | Style catalogue (`style_label`, `.webp` previews, preview/bake), One Button Prompt, variations, LLM rewrite presets, image captioning, wildcards |
| `ruinedfooocus/server/routes/chat.py` | Local GGUF chat model & `mmproj` projector discovery/catalogue, assistant CRUD, completions/streaming, document attachments |
| `ruinedfooocus/server/routes/settings.py` | Settings profiles (`default` + named profiles + `use_next_launch`), resolved paths (`app_root`, `data_root`, `resolved_paths`), compute choices |

### Tauri v2 + React Frontend (`frontend/`)

| Path | Responsibility |
| --- | --- |
| `frontend/src-tauri/` | Tauri v2 native window, backend process lifecycle commands (`get_backend_info`, `restart_backend`, `connect_remote_backend`), `reveal_in_folder`, icons (`128x128.png`) |
| `frontend/public/` | Bundled static fallbacks served from `/`: `init_image.png` and `logo.png` |
| `frontend/src/styles/index.css` | Original RuinedFooocus themes (`dark` warm charcoal `#141414`/`#1b1b1b`/`#1e1e1e`/`#262626` + `#e05a1b` accent, `light` warm stone, `soft`, `monochrome`), `color-scheme`, `.rf-segmented`, `.rf-hw-*` matrix classes |
| `frontend/src/components/Shell.tsx` | Left sidebar navigation with `/logo.png`, accelerator status pill (`ROCM`/`CUDA`/`XPU`/`CPU`), Online/Offline toggle, backend console drawer, toasts, download tray |
| `frontend/src/components/RfSelect.tsx` | Portal-based dark combobox/listbox (`role="combobox"`, `role="listbox"`, filter bar, keyboard navigation, viewport flip); replaces all native `<select>` elements across all 6 pages |
| `frontend/src/components/create/` | Create panels: `SavedSettingsPanel` (Saved settings (PNG)), `EvolvePanel` (prompt variations), `QwenRewritePanel` (Qwen Image 2.1 rewriter) |
| `frontend/src/pages/CreatePage.tsx` | Resilient preview stage (preloads step previews + `/init_image.png` & empty-state fallback), segmented inspector (`Main`, `Models`, `Power-ups`, `Prompt tools`, `Details`), sampling table, visual `.webp` style cards + bake/clear, templates, Details Changelog |
| `frontend/src/pages/EditorPage.tsx` | `EditorCanvas`, mask paint/erase, SAM point segmentation, inpaint/outpaint/upscale/rembg/detect/depth/SeedVR2/shaders/`image-transform` (Straighten, FSR 1–4 resize, crop, pad, rotate, flip)/`image-color`/`image-mask`/compose/image-grid, guided workflows |
| `frontend/src/pages/GalleryPage.tsx` | `Outputs` root banner, folder/sort controls, auto-refresh on job completion, lightbox, Slideshow mode (Play/Pause, 3s/5s/10s interval, Space key), metadata replay, download, prompt copy |
| `frontend/src/pages/ModelsPage.tsx` | Installed browser (`checkpoint`, `lora`, `upscaler`, `embedding`, `controlnet`, `vae`, `clip`, `chat`, etc.), component overrides, quantize tools, ComfyUI/Civitai/HF/Catalogue downloads, artwork fallbacks |
| `frontend/src/pages/ChatPage.tsx` | `llama.cpp` GGUF + catalogue loading, vision projectors (`mmproj`), file/image attachments, assistant editor, streaming completions |
| `frontend/src/pages/SettingsPage.tsx` | Search bar, Appearance/Theme/16 locales, Profiles (`Next` launch badge & selector) & resolved project-folder storage paths, `"Supported on this PC"` interactive hardware matrix (`Image generation`, `Chat & prompt LLM`, `Background removal`), Native Component Updates channel/revisions, Connections & Startup Defaults, Maintenance (`Cache Storage` breakdown & targeted Clear + PyTorch reinstall toggle + Unload models) |

## Completed & Verified So Far

All of the following were verified after commit `77d9cff8` (isolated CPU test harness + live CPU/offline browser checks against real project folders `D:\RuinedFooocus\models` and `D:\RuinedFooocus\outputs`):

1. **Builds & static checks**:
   - `npm.cmd run typecheck` (`tsc --noEmit`) — exited `0`
   - `npm.cmd run build` (`vite build`, 1612 modules) — exited `0`
   - `cargo build` (`frontend/src-tauri`) — exited `0`
   - Zero `import gradio` / `from gradio` / `gradio_api` outside `ruinedfooocus/backends/vendor/`
2. **Python CPU & localization suites**:
   - `venv\Scripts\python.exe tools\check_cpu.py` — `113` tests passed (`OK`), including [tests/test_server_api.py](../tests/test_server_api.py)
   - `venv\Scripts\python.exe tools\check_translations.py` — all 16 locales pass (`2261` entries, `0 missing entries`)
3. **Live CPU/offline UI & real project-folder checks** (`launch.py --cpu --offline --skip-dependency-install --backend-only`, temporary `--settings _verify_ui_profile` cleaned up afterward):
   - **Create preview & theme**: Sidebar `/logo.png` and stage `/init_image.png` preview loaded (`HTTP 200`, non-zero bounding boxes, zero broken icons); warm charcoal RuinedFooocus palette and `.rf-segmented` tabs verified.
   - **Selectors**: Dark `RfSelect` `[role="listbox"]` popups verified on `Image model` and `Size` with `0` remaining `<select>` elements across `frontend/src/`.
   - **Gallery**: Loaded real `D:\RuinedFooocus\outputs` (`58` indexed images), rendered thumbnails, sort (`Newest`/`Oldest`), and folder filtering cleanly.
   - **Models**: Loaded real installed models (`30` items across checkpoints/LoRAs/VAEs/CLIP/ControlNets/GGUF), ComfyUI template `.webp` artworks (`100/100`, HTTP `200`), and Bundled Catalogue artworks (`392/392`).
   - **Settings**: Displayed `"Supported on this PC"` matrix (`Image generation` with `Automatic`, `CUDA`, `ROCm 2.15.0+rocm10.2.0 Installed`, `XPU`, `CPU`; `Chat & prompt LLM` with `llama.cpp` `Vulkan Installed` & `xllamacpp`; `Background removal` `ONNX Runtime`), `Set as main` -> `POST /api/v1/hardware/select` (`HTTP 200`), and resolved paths inside `D:\RuinedFooocus\models\...` and `D:\RuinedFooocus\outputs`.

## Verified on the GPU (RX 7900 XTX, ROCm, `--backend-only`)

- **Create:** SDXL (also with Hires fix to 1536 px and with Canny ControlNet), Anima (with Turbo mode), Ideogram 4.6 (magic prompt shown as "Writing the prompt · N tokens") and Qwen Image 2.1 GGUF generate through their ComfyUI templates with live WebSocket previews. Each model starts at its recommended size; the Sampling table under Model Defaults shows the workflow's own values. Saved metadata records the sampling the workflow ran.
- **Reuse setup:** Gallery's Reuse setup fills Create (prompt, model, size, seed, workflow, LoRAs, upscale) and restores the image's sampling as Own settings. Upscaled and Hires images return their generated size.
- **Saved settings (PNG):** a selected PNG applies its model, LoRAs, sampling and size to new prompts; a missing model is reported.
- **Automatic upscale:** Create's Upscale list holds the presets (AMD FSR 1–4, anime and general upscalers, registered 2×/4× models); the workflow upscales each result (checked with 2× AMD FSR 4 and 2× RealESRGAN).
- **Prompt tools:** One Button Prompt with its options, chat-model rewrite, prompt variations (method, strength, count, `---` batch) and the Qwen Image 2.1 rewriter (preview, apply, undo; then generated with Qwen Image 2.1).
- **Follow model recommended size:** on by default; a manual size turns it off; turning it on applies the model's size.
- **Failures:** a failing job ends as `failed` with its reason, shown as a toast (errors stay 10 s).
- **Gallery:** new images appear first under Newest as soon as they are saved; thumbnails are served as WebP.
- **Editor:** inpaint with a painted mask, outpaint, prompt edit (image-to-image for SDXL), upscale, remove background (with Reprocess transparent images), Compose on a Gallery background, Undo, history thumbnails (original plus each step), and the three guided workflows, including background from a prompt. When 64 histories are saved the least recently used is dropped.
- **Chat:** choosing LFM3 and sending loads it and streams the reply; the model list shows each installed model once; vision image questions and document attachments answer. With the image switch on Run, Chat generates the picture with the Create defaults (at the model's recommended size) and shows it with Open in Editor.
- **Models:** search filters as you type; a catalogue download shows progress and flips the card to Installed when done; Cancel stops it and leaves no partial file.
- **Describe image:** `/api/v1/prompting/caption` captions with the installed vision model.
- **Desktop shell:** the debug build opens its window and works against a running backend (`RF_BACKEND_URL`). It also starts its own backend (about 9 s to ready), Restart backend moves it to a new port and the page follows, and closing the window stops the backend. `RF_BACKEND_ARGS` adds `launch.py` options (for example `--settings dev --skip-dependency-install`). An installed copy that cannot find `launch.py` offers Choose RuinedFooocus folder and remembers the folder. `npx tauri build` produces an MSI and an NSIS setup (about 4 MB each). With the CSP, images, API calls and the WebSocket work and the console shows no violations (checked through WebView2 remote debugging).

## Remaining / Unverified Work for Next Chats

These areas have **not yet been tested end-to-end** on physical hardware or in the packaged desktop shell and should be tackled next:

1. **Remaining image checks**:
   - Partial-mask SDXL inpainting gives poor results with the SDXL base model; an SDXL inpaint model or the Fooocus inpaint patch would be needed. SeedVR2, NVIDIA CUDA and Intel XPU are untested.
   - Not in the desktop UI yet, for models that are not installed here: the Krea 2 style LoRA controls and the Qwen Layered layer source image (layer count is present).
2. **Desktop packaging**:
   - Installing the MSI or setup on another PC, and `tools/build_windows_portable.py`, which does not include the desktop app yet.
3. **Online mode**:
   - Live Civitai and Hugging Face popular feeds and the runtime install actions (`/api/v1/hardware/install`).
4. **Remaining UI / UX Verification & Mobile Polish**:
   - Newly added feature parity (visual `.webp` style cards + bake/clear, Details Changelog, Gallery Slideshow pause/interval, Editor `image-transform`/FSR/`image-color`/`image-mask` tools, Settings search, Next Launch profile, Cache Storage breakdown + targeted Clear, Native Component Updates channel, and PyTorch reinstall toggle) verified in desktop CPU mode; responsive/mobile viewport checks and Editor brush/mask ergonomics polish remain open for follow-up.

## Quick-Start & Rules for Continuing

- Always use Windows PowerShell-compatible commands: `npm.cmd` (not `npm.ps1`), `;` + `$LASTEXITCODE` checks, `venv\Scripts\python.exe`, and `tools\check_cpu.py`.
- For isolated headless/browser checks against real project folders without polluting user settings:
  ```powershell
  Remove-Item Env:RF_DATA_DIR -ErrorAction SilentlyContinue
  Remove-Item Env:RF_SESSION_TOKEN -ErrorAction SilentlyContinue
  venv\Scripts\python.exe launch.py --cpu --offline --skip-dependency-install --backend-only --port 7879 --settings _verify_ui_profile
  ```
  Delete `settings\_verify_ui_profile` when finished and never disturb unrelated running servers, `.claude/`, `models/`, `outputs/`, or existing user profiles.
- Re-run `npm.cmd run lint`, `npm.cmd run typecheck`, `npm.cmd run build`, `cargo build` (`frontend\src-tauri`), `venv\Scripts\python.exe tools\check_cpu.py`, and `venv\Scripts\python.exe tools\check_translations.py` after changes, and end commits on `tauri` with `Assisted-by: LLM`.
