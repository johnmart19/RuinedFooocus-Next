# Desktop app status and open work

This is the engineering handoff for the **`tauri` branch** of
`https://github.com/johnmart19/RuinedFooocus-Next`: what the app is, what has been
verified, what is still open, and the rules for working on it. `main` is the older
Gradio-based app and is not developed here.

### Download and local access behavior

- Civitai catalogue and pasted model links use the profile's saved service key.
  The publisher's checksum verifies the file even when the listed size is
  rounded. Verified workflow JSON files and archives are saved under the data
  directory's workflows folder for manual use.
- Downloads includes audio.cpp packages, audio.cpp and Sculta runtime installs,
  and dependency transfers for image, Audio, and Chat jobs. Stop cancels the
  associated preparation. Maintenance can clear idle retained download parts.
- A model's split parts and vision projector show "Part of" their model; Stop on
  the model stops them unless another download (running, paused, failed or
  finished) or a request of their own needs them, also after a restart. A failed
  download has Retry (same entry and owners); a failure names the host and HTTP
  status, never the URL. A downloaded model whose encoder or VAE cannot be queued
  gets a failed entry whose Retry queues what is still missing. A custom model
  folder that does not exist is never created (it may be an unplugged drive): the
  download fails with how to fix it.
- A same-origin browser on the loopback interface can use a desktop-launched
  backend without signing in when account authentication is off. The running
  OpenAI-compatible API can switch MCP from API & Security.

## What the app is

- **Desktop shell:** Tauri v2 (`frontend/src-tauri/`). It starts the Python backend
  (`launch.py --backend-only`), shows its log while starting, and offers **Restart
  backend**, **Repair and restart** (`launch.py --repair`), **Choose RuinedFooocus
  folder** and **Connect to remote backend**. `RF_BACKEND_ARGS` adds launch options;
  `RF_BACKEND_URL` attaches to a running backend.
- **The app's page is not the server's page:** it has the address
  `http://tauri.localhost` (Linux: `tauri://localhost`), the server
  `http://127.0.0.1:<port>`, with a new port and session token at each start. So every
  address of a picture, video or link goes through `mediaUrl()`, which adds the token and
  corrects an address kept from before a restart. The page can read an answer only with
  CORS headers (`CORSMiddleware` stays outermost), and it has no cookies: at an RF it did
  not start, `/api/v1/auth/me` and the sign-in give it a token instead. A check in a
  browser shows none of this.
- **Closing the window ends the backend.** While this PC's backend is ready, Rust asks the
  page (`close-asked`, `src/close_guard.rs`); the page lists the running jobs, downloads
  and chat reply (`lib/stillRunning.ts`) and offers **Keep running** and **Close anyway**.
  With nothing running the window closes at once. It also closes when the page says nothing
  for 2 seconds, and when X is clicked again while the question is open (not within 0.7
  seconds: that is a double click).
- **The backend never outlives the app.** Windows ends it with the app's job object, also
  after a crash (`src/session_job.rs`); on Linux it watches the app's process
  (`app/desktop_parent.py`). A port taken while the backend starts is replaced by the next
  free one; the app reads the address from `RF_SERVER_READY`.
- **Another PC at the start:** `remote.txt` in the app's settings folder holds only the
  address (`src/remote.rs`). The page asks that PC first; without an answer it offers
  **Try again** and **Use this PC**.
- **Microphone on Linux:** WebKitGTK needs its media stream setting and a yes to its
  permission request; both are given to RF's own page only.
- **UI:** React 19, TypeScript 7, Vite 8, Tailwind CSS 4, Zustand 5 (`frontend/src/`).
  Grouped sidebar navigation: **Workspaces** (**Images**, **Video**, **3D**, **Audio** — with Audio
  split into **Speech** and **Music & sound**) and **Library & Tools** (**Gallery**,
  **Models**, **Chat**, **Settings**). Each workspace separates generation (**Generate**)
  from processing/editing (**Edit & Inpaint** for images, **Edit** elsewhere) while keeping independent per-workspace/per-engine drafts. Every size
  is in `rem`; the root size grows with wide windows and follows **Settings → Appearance &
  Language → Text scale**.
- **Backend:** FastAPI + WebSocket (`ruinedfooocus/server/`), REST under `/api/v1/*`,
  live job and download events on `/api/v1/ws`, OpenAI-compatible `/v1/*` with `--api`,
  and MCP at `/mcp` with `--mcp`.
- **Image generation:** ComfyUI only, through ComfyUI's official workflow templates
  (268 templates mapped in `resources/comfy_template_classes.json`), plus 12 RF-owned
  graphs for models ComfyUI ships no template for (Stable Cascade, AuraFlow, PixArt,
  Hunyuan DiT and Image 2.1, Cosmos Predict2, Mochi, SVD, Hunyuan3D 2 mini, SDForcer; see
  [ComfyUI templates](integrations/comfy-templates.md#rfs-own-templates)).
  Families, sizes, sampling, tasks, model files and options all come from ComfyUI and
  update with it. See [ComfyUI-native design](comfyui-native-design.md).
- **Chat:** llama.cpp with GGUF models; replies render as Markdown.
- **Pins:** ComfyUI after v0.50.0 (SDForcer), `42fcf290e59d10fc02f0ffeda9a2be8232402b88`, and
  ComfyUI-GGUF `a52d801c2a`, recorded in `ruinedfooocus/app/bootstrap.py`; the update
  channel in Settings can move them.

## Source map

| Path                                                         | Responsibility                                                                                                                              |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `ruinedfooocus/server/routes/generation.py`                  | Create jobs, model config (template options, sizes, sampling, layered), replay, PNG presets, defaults                                       |
| `ruinedfooocus/server/routes/editor.py`                      | Editor sessions, ComfyUI workflow list (`/workflows`) and runs, masks, image tools, guided workflows                                        |
| `ruinedfooocus/server/routes/models.py`                      | Installed models, components, `/tasks` (Download → Recommended), catalogue, Civitai/HF popular feeds, downloads, checkpoint inspect/convert |
| `ruinedfooocus/server/routes/chat.py`                        | Chat models and projectors, assistants, completions, document attachments                                                                   |
| `ruinedfooocus/server/routes/settings.py`                    | Profiles, paths, compute choices, Civitai API key                                                                                           |
| `ruinedfooocus/server/routes/system.py`                      | Health, bootstrap, hardware matrix and installs, maintenance                                                                                |
| `ruinedfooocus/features/generation/comfy_templates.py`       | Choosing, binding and running ComfyUI templates (Create and Editor)                                                                         |
| `ruinedfooocus/backends/comfy/template_classes.py`           | Template → ComfyUI model class map, rebuilt at backend start after an update                                                                |
| `ruinedfooocus/core/media_files.py`                          | Video (audio, 3D) result files: kind, size, poster frame, settings sidecar                                                                  |
| `ruinedfooocus/features/models/model_tasks.py`               | Tasks and models for Models → Download → Recommended                                                                                        |
| `ruinedfooocus/packaging/package_plan.py`                    | Package installs; `pip check` scoped to RF's own packages                                                                                   |
| `frontend/src/pages/*.tsx`                                   | Workspace, Gallery, Models, Chat, Settings, and Editor views                                                                                |
| `frontend/src/components/workspace/*.tsx`                    | Workspace header, stage preview, prompt dock, sampling table, and Image/Media inspectors                                                    |
| `frontend/src/lib/{workspaceCapabilities,requestBuilder}.ts` | Model-aware capability derivation, switch reconciliation, validation, and leak-free request builders                                        |
| `frontend/src/stores/useWorkspaceStore.ts`                   | Isolated draft state across Images, Video, 3D, ComfyUI Audio, and Audio.cpp                                                                 |
| `frontend/src/components/editor/WorkflowPanel.tsx`           | Editor's ComfyUI workflow picker, options, mask and extra-image slots                                                                       |
| `frontend/src/components/models/TaskBrowser.tsx`             | Models → Download → Recommended                                                                                                             |
| `frontend/src/components/chat/ChatMarkdown.tsx`              | Sanitised Markdown for Chat replies                                                                                                         |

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
  action (change stays inside the mask), RGB curves (Editor → **Filters: sharpen, blur, light**), and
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
- **Narrow windows & responsive shell:** at `md` (`820 px`) the sidebar collapses to a
  `64 px` icon rail (with stacked status dot, Offline toggle icon, and console icon) so
  `<main>` keeps full horizontal width, and stacked Stage/Prompt/Inspector panes scroll
  cleanly without clipping; no page overflows sideways.
- **Workspace UI rework & GPU + Online verification (2026-12-16):** verified across all five
  engines (**ComfyUI Images**, **ComfyUI Video**, **ComfyUI 3D**, **ComfyUI Audio**,
  **Audio.cpp**) via `frontend/` unit tests (`145/145` passing across `47` suites) and live
  automated browser inspection at `1440×900` on ROCm (`2.15.0+rocm10.2.0`) + Online mode
  (zero console errors; verified 4-tab `Images` inspector without a `Details` tab,
  full-height `Cards`/`Compact` Models/LoRAs/Embeddings grids, `Current model family only`
  LoRA filter, `Download missing` component gating on both Inspector & Models, collapsed
  grouped `Wildcards` with counts & search, calm `3D` initial state without premature route
  alerts, single-source Download tab suppression on `Video`/`3D`, audio sample playback on
  ACE-Step templates, real `24.0 GB` (`23.98 GiB`) GPU VRAM reporting in Recommended
  and `audio.cpp` with amber over-budget indicators above `95%`, live online Civitai Image
  [`86/94` cached thumbnails], Civitai LoRA [`81/96`], and Hugging Face Chat [`11/60` +
  fallback] previews with zero broken `<img>` elements, and bounded live ROCm GPU generation
  of `anima-base-v1.0.safetensors` with `__colors__` wildcard in `34.09 s`, `+251.4 MB` peak
  and `+211.7 MB` post-run shared GPU memory delta).
- **Models:** **Recommended** list (live verified `Text to Image`, `Image Edit`, linked-canvas
  templates fixed), catalogue downloads with progress and cancel, live popular feeds
  (Civitai Image models 94 items, Civitai LoRAs 96 items, Hugging Face Chat 60 items returning
  HTTP 200), `audio.cpp` catalogue sizes (`3` packages without published HF files return HTTP
  `404` and accurately show `Size unavailable`), Civitai downloads that need login (with an
  API key), checkpoint inspect & quantization/FP16/BF16 conversion drawer.
- **Chat:** GPT-OSS 20B and LFM3 load on send and stream; `LFM3` text reply (`15.85 s`)
  and `SmolVLM2-256M` Vision LLM fallback (`0.42 s`, `+27 MB` shared memory) verified live
  on GPU against a generated PNG; Markdown tables, lists, code and `<br>` render;
  attachments are cited by their file names; vision questions work with built-in GGUF
  vision projectors or fallback Vision LLMs / Florence-2 / BLIP / tagger captioners,
  plus Latest generated / Gallery image attachment, **Image** generation, and
  Create prompt proposals; Settings **Local chat runtime** exposes **Refresh chat runtime**,
  **Reasoning defaults** (synced to Chat), **Chat model diagnostics**, and **Documents and
  RAG** settings.
- **Desktop shell:** starts its own backend, restarts, stops on close; MSI and NSIS
  builds (`npx tauri build`), and Windows portable ZIP (`tools/build_windows_portable.py`,
  bundling `RuinedFooocus.exe` when built); no CSP violations. Backend console (`lib.rs`,
  `consoleLogs.ts`, `BackendConsole.tsx`) splits `\r`/ANSI cursor-up frames, updates `tqdm`
  and `hf_xet` progress bars in place, highlights error/warn/progress rows, and offers
  Wrap, Copy, Clear, Height expand, and sticky Latest controls (`cargo test` 5/5 passing,
  `consoleLogs.test.ts` + frontend suite 148/148 passing, verified in live browser).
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
  `3D templates` (`3D Model`, 12 templates) are listed in `Models → Download → Recommended` and
  `Models → Download → Recommended`. Verified live on RX 7900 XTX ROCm GPU:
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
- **audio.cpp live runs (2026-12-14/15, `3a735846`–`566b3949`, RX 7900 XTX,
  v0.9.8-mr3-acemusic Vulkan, jobs API):** separation (DBS-TIGER, 3 stems),
  classification (CED tiny, "Speech synthesizer 65.3%"), turn detection (Smart
  Turn, end of turn 98.9%), wake word (openWakeWord "alexa", nothing found),
  enhancement (ReUSE), voice conversion (Tone Color VC), MIDI (Dettato, `.mid` in
  the Library), diarization (Nemotron 3, one speaker 0–2.52 s), Talking Video
  (TalkingHead realtime: 768×768 25 fps MP4, 63 frames with 2.51 s AAC from a Krea 2
  portrait, 6.3 s), voice design (Irodori v4 Small, 4.28 s of speech), music (Stable
  Audio 3 Small, 10.0 s stereo), sound effects (6.0 s), audio editing from init
  audio and by inpainting a 1–2 s mask (6.0 s each) and singing voice conversion
  (SoulX-Singer SVC, 2.51 s). Streaming Kokoro: chunks played about every 0.8 s before the job finished; Stop ended the
  job cancelled and the server took the next request 0.2 s later. These runs found
  and fixed: seeds outside the signed 32-bit range, raw JSON classification and
  turn results, an empty wake-word result, SoulX SVS/SVC and Irodori 500M packages
  offered for tasks their checkpoints cannot run, and options with no effect.
- **audio.cpp contract and checks (2026-12-14, `a247c0f7`):** request and model
  settings of the same name are separate controls; jobs are refused before
  queuing for a package that isn't installed, a task its variant doesn't run,
  unknown or stale options, wrong types, non-finite numbers and out-of-range
  values (Kokoro speed must be > 0); data-file uploads are type-checked;
  downloads cancel mid-file, retry and check Hugging Face first (Chatterbox Turbo
  F16 is not published); MIDI results are in the Library; talking-portrait
  families encode their frames to MP4. Live runs found and fixed two server
  refusals the stand-in checks could not see: an undeclared `seed` (FireRed VAD)
  and a missing request `language` (Qwen3 forced aligner). Then, on the RX 7900
  XTX from the Editor UI: FireRed VAD on a 2.7 s clip → one speech segment
  0.00–2.71 s; the Qwen3 forced aligner with its transcript and `en` → two timed
  spans covering the sentence.
- **audio.cpp (2026-12-14):** installed from **Models → Download → Audio → audio.cpp** (release
  v0.9.8-mr3-acemusic, Vulkan build, SHA-256 checked; 165 model families listed).
  Kokoro 82M Q8_0 from Create → Audio, voice `bm_george`: 9.7 s including server
  start, no shared-memory growth; Qwen3-ASR 0.6B transcribed results word for word
  (`6.55 s`, +0.0 MB shared memory). Fish Audio Drama 3 (`fish_drama3_small_iq3_xxs`,
  9.74 GB, no official ComfyUI template): Create → Audio TTS (`19.8 s`, +0.8 MB
  shared memory, 2.28 s 44.1 kHz WAV), Editor → Audio Voice Cloning (`13.06 s`,
  +1.2 MB shared memory, 2.55 s WAV) with `text_chunk_mode` preset enum choices and
  directly visible `reference_text` field. Create lists `tts`, `music` and `sfx`
  audio.cpp packages (`<package>@<task>`), `audiocpp_server` maps long task names
  (`clone` → `clon`, `music`/`sfx`/`edit` → `gen`, etc.), and the Editor's audio
  and video media views list cloning (`clone`), separation (`sep`, saving each stem),
  voice conversion (`vc`/`svc` with reference-voice upload), enhancement (`s2s`),
  editing (`edit`) and speech recognition (`asr`, returning text to the panel),
  converting non-WAV audio/video tracks with PyAV. Reuse setup restores the model,
  voice and text.
- **Editor and media workflows verified on RX 7900 XTX (2026-12-14):** Depth
  Anything 3 video depth 12 s; frame interpolation 25 → 49 frames at 48 fps in 8.6 s
  (its model downloaded on the first run into `models/video/frame_interpolation`); SDPose
  pose maps 34 s; Wan 2.1 Fun Control (reference image + control video, 77 frames at
  960×544) 19 min; RelayVSR 2x video upscale (`utility_relayvsr_video_x2_upscale`)
  on a 25-frame `640×352` clip → `1280×704` in `4.61 s` (+0.0 MB shared memory,
  `1.4%` peak 3D engine); SAM 3D Body (`utility_sam3d_body`) on a 25-frame `640×352`
  person clip in `48.89 s` (+252.2 MB shared memory, `3.0%` peak 3D engine, output
  MP4 + 1.22 MB `.glb` mesh); SCAIL-2 int8 Character Replacement
  (`video_wan21_scail2_character_replacement_int8`) on a 25-frame `640×352` clip +
  portrait in `76.61 s` (+884.2 MB peak shared memory, `4.9%` peak 3D engine, two
  output MP4s); VOID video inpainting on `fox_small_640.mp4` cleanly (`295.73 s`,
  tiled VAE fallback logs present). Anima (`30.45 s`, +254.9 MB shared, `8.7%` peak
  3D), Qwen Image Edit 2511 (`image_qwen_Image_2512` 50 steps `181.94 s`; two-image
  `image_qwen_image_edit_2511` 40 steps `569.3 s` at `~13.8 s/step`, `15.8%` peak 3D,
  +4.1 GB pinned DXCore shared memory), and Wan 2.2 5B (`88.16 s`, +0.0 MB shared,
  `8.8%` peak 3D) all run cleanly.
- **Large edit models & VRAM budget:** DynamicVRAM tracks PyTorch allocations
  (`expandable_segments:False`) with scaled Windows ROCm headroom (`total_vram // 6`,
  capped at 4 GiB) via `EXTRA_RESERVED_VRAM` and `set_simple_vram_headroom`, keeping
  Qwen Image Edit 2511 partial loads (`~14.6 GB` VRAM + `~4.5 GB` pinned RAM) under
  `DXCore` budget at `~13.8 s/step`. Note: capping PyTorch's allocator with
  `torch.cuda.set_per_process_memory_fraction` breaks SeedVR2 video upscaling on
  Windows ROCm (`VAEEncodeTiled` `comfy/ldm/seedvr/vae.py` `F.conv3d` requests
  28.69 GiB under MIOpen and raises unrecoverable OOM), so allocator-fraction
  capping is not enabled.

- **Interface pass (2026-12-15, `58540b14`–current, WebUI on a CPU test
  backend):** at 1024 × 680 the preview grows from about 290 to 430 px (icon
  sidebar below 1280 px, narrower inspector, one-row tabs), checked also at 125 %
  text, light theme, 820 px and 1920 × 1080 with no horizontal overflow and
  Generate in view. Create → Kokoro speech → result bar → Process → back keeps
  the draft, result and Editor source; Save produced the file with its name
  (180 KB WAV); Copy reports a blocked clipboard instead of "Copied"; a blocked
  Generate focused the prompt; reload restores drafts (session only), the page
  and recent results; Gallery shows readable settings and Reuse restored
  audio.cpp, Kokoro, prompt, speed and seed; FireRed VAD's time range played
  the source from 0.39 s; Escape closing a list no longer stops a running job;
  with an API job running, Stop on Images cancelled only the Images job. The
  Editor's workflow list fell from about 2.5 s to 0.17 s.

- **ComfyUI update to v0.49.3 (2026-12-19):** the stable channel moved ComfyUI
  from v0.49.2 and installed its packages (workflow templates 0.11.142, template
  JSON 0.1.165); the map of workflows to model classes rebuilt in the background
  (262 workflows, a few minutes, reading model headers from Hugging Face; two
  gated Flux 2 Klein 9B files take their family's class). `tools/comfy_coverage.py`
  against it: 276 templates, 2,556 options, 7,082 page cases, 0 failures (after
  tying SenseNova U16's new Review Image options to its Self-correction switch).
- **ComfyUI options and continuity (2026-12-15, `e6771386`):**
  `tools/comfy_coverage.py` on CPU against ComfyUI d17e3b67 and template JSON
  0.1.157: 273 templates (255 mapped, 68 classes, plus Editor media workflows),
  0 conversion errors or link type mismatches. Of each graph's literal widgets:
  2,828 RF controls, 966 model files, 2,844 routing, 134 output details, 81 on
  branches no switch reaches (not listed), 1 unlisted (3D viewer state), 0
  switches or choice inputs left unlisted. 2,460 listed options (565 behind a
  switch or choice), each set with only the parent states it needs: 0 that
  crash, write elsewhere or change nothing; every switch also set to its default
  without effect. 6,868 page cases (Create for plain image and media configs,
  badge, reset, untouched, reuse; the image Editor's panel) reach the right graph
  input; 179 options of Automatic's 23 templates for the installed checkpoints
  pass through the model-backed composer. Graph checks, not live runs.
  Fixed this pass: SenseNova's turbo pair (only the active Steps and CFG show,
  count and send; "Setps" reads Steps), choice inputs under an untouched parent
  (a temperature under Sampling Mode left at "on" is sent), DA3Render's Output
  (sky mask drops the depth fields and adds "colored"), str-Enum choice keys
  (SeedVR2's scale multiplier was silently dropped), mask previews (Anima's
  inpaint graph broke after the SAM3 change), and the Editor's "ready" message
  after a failure.
  Live on the RX 7900 XTX through the GPU test app: SenseNova Turbo on with 9
  steps sampled 9 steps (1.3 s/step, 2368 × 1760, clean image); Depth Anything 3
  through the Editor API gave a sky mask with Output = sky_mask and a full depth
  map by default; Anima inpainting with a painted mask changed only the masked
  area (mean pixel change 45.7 inside, 0.0 outside, size kept, 14 s). In the
  WebUI (1440 × 900 and 1024 × 680 at 125 % text): the SenseNova cases above
  with intercepted job requests, the Gallery 440 ms / 70 ms selection race,
  Gallery and Editor state across pages, an intercepted Editor failure after
  leaving the page ("The edit in Images failed: …"), no horizontal overflow.
  Then, live: a Depth Anything 3 Editor run started and left for the Gallery
  showed the dot on Images, then "The edit is ready in Images." and a new step.
  Video (Wan 2.2), 3D (TripoSplat, held until its required input image),
  ComfyUI Audio (ACE Step) and audio.cpp (Drama 3, streaming) each built their
  own request. Keyboard: Tab runs sidebar → task tabs → prompt → Generate →
  inspector with a visible ring, the inspector tabs take one stop, and every
  number field has a name. The light theme is readable on Images. Sentence-long
  workflow labels became short names with the sentence as info.

- **ComfyUI review at d136df35 (2026-12-15):** `tools/comfy_coverage.py` on CPU
  now validates each default graph with ComfyUI one output at a time and fails on
  link type mismatches and missing required inputs: 273 templates, 0 conversion,
  type or required-input errors; 271 graphs have checks skipped only for missing
  local weights or example media. 2,500 listed options (601 behind a switch or
  choice) with 0 failures, 0 switches or choice inputs left unlisted, 6,981 page
  cases and 177 model-backed options with 0 failures. The run checks itself: each
  listed switch removed from the option list must come back as omitted (the old
  rule missed six, e.g. Krea 2's Prompt enhance), and a required input removed
  from a valid graph must be reported. Graph checks, not live runs.
  Fixed: a sampling edit replaced the selected workflow's options with
  Automatic's (Anima depth's Output type disappeared); Gallery reuse of a result
  made on defaults kept the draft's Turbo and 9 steps; SAM3D Body lost seven
  nested `format.mesh_style.*` inputs; Automatic merged Krea 2's prompt enhance
  (on for text to image, off for style reference) and SenseNova's max length
  (4096 vs 8192) under one default; structured widgets (crop regions, curves,
  bounding boxes, colour palettes, a FLOAT,INT frame rate) lost or shifted their
  saved values; list values reached ComfyUI as links; MiniMax's LoRA rows were
  empty; LTX-2 LoRA's lost video output link; 17 switch-node settings (prompt
  enhance, background removal, speed and distill LoRAs) were never offered.
  WebUI with intercepted requests (CPU test app): after a sampler edit on Anima
  LLLite Depth Control with Output = sky_mask, the job carried the workflow and
  `{"output": "sky_mask"}`; reusing a Turbo/9-step setup then one made on
  defaults sent "Saved default prompt", seed 7 and no template options. No GPU
  runs and no native window this pass.

- **UI polish review at a39854d2 (2026-12-15):** Generate waits for sampling
  edits (one ordered write queue, latest edit kept) and for the config of the
  current model, workflow and preset, and never sends an older config; a failed
  config load shows inline with Retry. Reuse of a saved result replaces the whole
  job (LoRAs, sources, controls, hires, media inputs) and keeps preferences.
  Automatic asks the server which workflow it would run (`POST
/generation/route`, same preparation and rules as a job) and shows, checks,
  counts and sends only that workflow's settings; "Automatic · Text to image".
  An explicit workflow that reads input images says which are missing. Dependent
  settings sit under their switch. SAM3D's shared nested inputs use the picked
  mesh style's limits and defaults (SCAIL 0.08 kept, OpenPose clamped to 0.05).
  Crop regions, tone curves, box layouts and palettes have visual editors; the
  Editor lists model-free basic image workflows (colour adjustment) without their
  shader code.
  WebUI with delayed and intercepted responses (CPU test app): a sampler edit
  whose reply took 882 ms, Generate 100 ms after it, sent the new sampler at
  1,057 ms; two quick edits with the first reply slower kept the second in the
  field, the saved settings and the job; reusing Anima LLLite Depth with a source
  and sky_mask, config delayed 1.8 s and Generate at 650 ms, sent the workflow,
  source and `{"output": "sky_mask"}` once the config landed; a failed config
  sent nothing and Retry recovered; SenseNova text-only routed to its text
  workflow and hid the edit prompt; a dragged Red curve point, a retitled and an
  added layout box, and a removed palette colour each reached the Editor request.
  Coverage (CPU, targeted templates, not the full run): self-checks run and are
  counted, SAM3D 56/56 options plus 16 branch checks. Not run this pass: the
  full coverage run (the PC was in use), GPU inference, the native window.

- **Desktop UX pass at c18d944c (2026-12-15, while the PC was in use):** browser
  checks only, against `tools/ui_fixture_server.py` (no backend, models, jobs or
  GPU; 0 job or run requests reached anything). Verified with fixtures: the large
  crop, layout and curve editors (Done applied, Cancel and Escape dropped, focus
  returned); after Add box and Reset all a box stays selected with its fields;
  Width can be cleared while typing, Enter commits, Escape restores; no button in
  the editor under 24 × 24 px at 125 % app text; Tab stays inside the editor;
  arrow keys move a crop; Automatic pending, failed (Generate blocked, no job) and
  Retry; a curve edited in the Editor reached the blocked run request alone;
  1440 × 900, 1024 × 680, 820 × 900 at 125 % text in German, light theme. Not
  checked: native window, real DPI, file drops, real generation.

- **UX pass at d2f3bf9f (2026-12-15, while the PC was in use):** browser checks
  only, against `tools/ui_fixture_server.py` (in-memory uploads and sized
  placeholder sources; no backend, models, jobs or GPU; 0 job or run requests
  reached anything). Crops on a real source: a 128 × 128 source shows the sheet
  mismatch with a stretch note, marks every region Outside and disables Done with
  the reason; Fit gives `[0,0,34,128] [33,0,30,128] [64,0,30,128] [96,0,32,128]`,
  and Done then Ctrl+Enter put exactly those in the blocked job body; a 3168 × 1344
  source keeps valid custom crops and fits the defaults without a stretch note; a
  failed source says so and leaves the crops alone. The visual editor's body ends
  above its footer at 820 × 680, 820 × 900, 1024 × 680 and 1440 × 900 at 100 % and
  125 % text, for crops and for a layout with 8 added boxes (0 controls under the
  footer; Canvas / Properties switch on the short window). Automatic answering
  without a workflow: reason beside Automatic and on Generate, no workflow
  settings, Ctrl+Enter sends no job and reveals the source field; adding a source
  routes to Edit with only Edit's settings; German at 820 × 680 / 125 % has no
  overflow. A page that throws now shows a per-page error with Reload this page
  instead of blanking the window (found when the Gallery met a reply without
  folders). Video and audio empty stages and the light theme checked at 1024 × 680
  and 1440 × 900. Not checked: native window, real DPI, file drops, real
  generation; the deferred live checks in Open work stay deferred.

- **Release 15.12.2026 GPU check (2026-12-15, RX 7900 XTX, isolated profile):** one
  image each, 1024 × 1024, seed 12345, Automatic: Anima and NovaAnime (anime
  prompt), Ideogram 4.6 (poster text spelled right), Krea 2, SDXL, Qwen Image and
  Qwen Image 2.1 all produced clean images. SenseNova was cancelled: another
  program held 15.1 GB of VRAM, so it ran from system RAM at 1.3 tokens/s. The
  Editor's colour-adjustment workflow failed every run ("exactly one image
  artifact") and now runs: on the curves branch the default curve took a test
  image's mean from 191.9 to 162.3 and a brightening curve to 221.5. Reference
  images on Automatic without an input image ran text to image and were dropped;
  Generate now refuses them. Release builds run in
  `.github/workflows/desktop-release.yml` (Windows: exe, MSI, NSIS, portable and
  source zips; Linux: .deb, .rpm, AppImage), checked by a manual run before the
  release.
- **Linux (WSL2, Ubuntu 26.04, Python 3.14, RX 7900 XTX), 2026-12-15:** a fresh
  clone first failed in `RuinedFooocus.sh` (and `RuinedFooocus.bat`):
  `entry_with_update.py` imported helpers a cleanup had deleted; they are restored.
  With `--rocm10` the install finished (one retry after a dropped download), the
  backend reported ready and PyTorch saw the GPU (a 1024² matmul ran). The missing
  unversioned `librocdxg.so` made AMD's profiler log that no GPU agents could be
  enumerated; RF now adds it. Not run on Linux: image generation, the desktop
  window.
  Second round, same rules: in German at 820 × 680 / 125 % the layout editor with
  10 boxes, the curve editor and the crop editor with its validation messages
  scroll entirely above the footer (scroll area ends at the footer's top); the
  disabled-Done reason has its own line (it had doubled the footer's height) and
  the crop Fit banner shows on both Canvas and Properties. Canvas zoom: a 40 px
  drag at 200 % moved a box 57 → 92 (35 canvas units, as expected); zoom keeps
  the view centre fixed and Ctrl + wheel the point under the cursor. 3D: an
  explicit Pixal3D workflow with an input image no longer reports a missing
  "Image to image" input, and Ctrl+Enter built the job with `media_image` (one
  intercepted write). Audio Editor: the source reads Voice to clone or Recording
  to analyse, from the workflow list captured from the backend. The per-page
  error boundary caught a Models crash on a reply without `items` (now guarded).
  Models and Gallery: full-name tooltips, kind badges, Clear search on empty
  results, Gallery search as you type (8 → 1 → 0 → 8). Not checked: audio player
  and timed-transcript results (no fixture job results), native window.

- **Week of 16.12.2026 (RX 7900 XTX, online):** API & Security on a CPU backend
  with WSL as a second device: keys required once created (401 without, 200 with),
  MCP behind the same keys, guest accounts limited to generating, blocking an
  address closing its pages, API, MCP and live connection within a second.
  Moving the user's 78 model files (290 GB) into the media folders: none failed,
  audio.cpp still found its 17 families; renamed Wan and Anima LoRAs in
  `models/autodetect` went to `video/loras` and `images/loras` by their weights.
  3D: Ideogram 4.6 full-body picture (1024 × 1536, 48 s) to Pixal3D (about 3 min,
  remesh 1024) and to Hunyuan3D 2.1 (60 s) + UltraTex (85–120 s, 4096 textures)
  on the GPU. Krea 2 with its own 8 steps (17 s sampling). Sculta and the
  ComfyUI mesh tools ran on the CPU only: a 142k-triangle Hunyuan3D mesh optimized
  to 32.8k with its colour, ORM and normal maps; a 263k mesh Sculta refuses
  decimated through ComfyUI; STEP and 3MF export. Then on the GPU: Optimize of
  the 142k-triangle UltraTex model to 25% in 99 s (331 s before metal, roughness and
  AO moved to 1024), Pixal3D's 700k triangles to 70k in 126 s, Unwrap in 87 s,
  textured renders in 6 s, with no Sculta fallback; Sculta v0.4.7 installed from
  the app, Inspect in 113 ms, a 24.5 MB STEP and a 2 MB 3MF export.
- **3D characters and large pictures (2026-12-22, RX 7900 XTX):** Pixal3D multi-view
  with **3D quality: Best** built characters from one picture with all sides (Krea 2,
  Ideogram 4.6, Nova Anime, JANKU) in about 6.5 minutes each, 170 to 190 MB. **Redraw
  the face** mended the eyes of three of them in under a minute each. Anima, JANIMA,
  WAI and PastelMix often repeat the front view or draw no profile; RF then says which
  side is missing. 4K pictures through tiled refining had no visible seams with Klein,
  Krea 2, Ideogram, WAI, Anima and MOSS. The anime tagger gives the same scores on the
  graphics card as on the CPU (0.35 s instead of about 2.5 s). Hunyuan3D multi-view
  used the same picture with all four sides: 80 s for a correct but plain shape without
  colours, so Pixal3D is the one to use for characters.

## Open work

Ordered by value. Each item names where to start.

1. **Bundled model lists ([model sources](model-sources.md)):** RF keeps lists only where
   no updatable source exists. `tools/check_model_links.py` checks them; the page says
   how to re-pin. Left to do:
   - Retire the legacy `IMAGE_COMPONENTS` slot table and `clip.json`, `vae.json`,
     `native_image_components.json` with it. Templates name their own encoders, but the
     table still drives component overrides (`features/models/component_profiles.py`),
     component planning (`features/generation/image_preparation.py`,
     `features/models/image_components.py`), Civitai family matching
     (`popular_models.py`), guidance and LoRA-hook availability
     (`features/image_editing/image_guidance.py`, `lora_hooks.py`). Bernini
     (`BerniniImage`, `bernini_image.json`) is not a ComfyUI model class and has no
     template; check whether anything still runs it, then remove it like SD 4x.
2. **Gated templates:** **Settings → Connections & Keys → Hugging Face token** saves
   a token in the profile's `secrets.json` (sent only to `huggingface.co`) and surfaces a
   direct prompt when a gated download returns 401/403; sibling templates with matching
   ComfyUI model labels supply the class. Live gated downloads (FLUX.2 Klein 9B) remain
   untested until run with a user account that accepted the licence.
3. **Release checks:** install the MSI on another PC and run the portable ZIP on a PC
   without RF's development setup.
4. **audio.cpp beyond what ran live:** 19 package/tasks have run on the GPU (see
   Verified). `tools/audiocpp_coverage.py` checks every routed package/task (797 of
   870 declared; the rest are variant, component or format exclusions) through the
   frontend's payload code, the backend preflight, the pipeline with a stand-in
   server and oracles from the raw spec and the server's OpenAPI schema; the same
   run against audio.cpp `main` (171 families) passes. Simulated installs are not
   live runs. Still to run live, smallest first:

   | What                   | Smallest model                        | Download     | Needs                              | Passes when                                                                                 |
   | ---------------------- | ------------------------------------- | ------------ | ---------------------------------- | ------------------------------------------------------------------------------------------- |
   | Fixed adapter          | Qwen3-ASR 0.6B (installed)            | adapter only | an audio.cpp LoRA for it           | transcript changes with the adapter, None restores the base result, strength change reloads |
   | Music from a score     | SoulX-Singer SVS Q8_0                 | 1.1 GB       | reference and target metadata JSON | singing follows the score                                                                   |
   | Other Talking Video    | LatentSync Q8_0                       | several GB   | FFmpeg on PATH                     | MP4 with lip-synced frames and the driving audio                                            |
   | Streaming design/clone | Irodori v4 Small, Drama 3 (installed) | none         | —                                  | chunks play before completion; Stop cancels                                                 |

   Fish Drama 3 per-request adapters run against audio.cpp main's spec in tests
   (fixtures); the installed release declares no adapter slot for Drama 3, so the
   app shows none.

5. **Windows ROCm video workflows:** repeat complete SeedVR2 and VOID jobs with
   the [bounded VAE passes](integrations/amd-runtime.md#video-vae-workspaces)
   and inspect seams and temporal continuity. Both codecs passed separately
   on the RX 7900 XTX. Using
   `set_per_process_memory_fraction` inside `vram_budget.py` is incompatible with
   SeedVR2 (`F.conv3d` in `comfy/ldm/seedvr/vae.py` fails with a 28.69 GiB MIOpen
   allocation request inside `VAEEncodeTiled`).
6. **Media workflows not yet run here:** Wan VACE (shipped templates wire the
   32.29 GB `wan2.1_vace_14B_fp16` + 10.59 GB `umt5_xxl_fp16` weights as active,
   exceeding 24 GB VRAM without 1.3B template switching). Avoid Pixal3D's voxel
   detail 2048 with structure grid 64 on 24 GB: it overflows VRAM (about 14 minutes
   per step).
7. **Desktop-only behaviour not checked in the native window:** file drops with
   `dragDropEnabled: false` on WebView2 (at different display scales), the native
   Save As dialog and `save_result_copy`/`save_result_bytes` writes, Show in
   folder in Explorer, window restore and second-launch focus, notifications,
   and the real Windows DPI scaling. These are covered by Rust unit tests, a
   mocked bridge in the frontend tests and browser checks of the same pages.
8. **Intel iGPU (Iris Xe, Tiger Lake):** verified on an i5-1135G7: fresh install via
   `RuinedFooocus.bat` (CPU PyTorch, interface built by the launcher), models
   downloaded through RF, SYCL hidden, shared-memory meter, `build_desktop.bat`
   producing the MSI, setup.exe and portable zip. Integrated Intel and AMD GPUs
   are recognised; **Automatic** picks OpenVINO on an Intel iGPU without XPU and
   runs Anima, SDXL and PixelDiT there as saved static denoisers (see
   [runtime](runtime-and-troubleshooting.md#integrated-gpus)), with model-only
   LoRAs merged in and the VAE decoder on the GPU too: a turbo-LoRA Anima
   512×512 image takes 33.6 s once prepared, SDXL 512×512 (12 steps) 37.7 s and
   1024×1024 (20 steps) 265.5 s. The first Anima prediction matched PyTorch
   within 0.63 % relative error. GPU detection keeps adapters missing from
   torchruntime's PCI database (33 current Intel IDs in 2.31.0: Meteor, Arrow,
   Lunar and Panther Lake, newer Alder/Raptor Lake, Battlemage) through
   `hardware_inventory.scan_gpus`, named from Windows or `lspci`, for the
   installer's PyTorch choice and the runtime backends; covered by unit tests
   only. Changing image size or model frees the previous iGPU model first.
   Open: integrated-GPU classification beyond the Iris Xe comes from PCI IDs
   and names, not from running hardware (UHD, Iris Plus, Core Ultra, Arc, AMD
   APUs untested); SD 3.5 (no ComfyUI wrapper hook, 14.5 GB T5 in RAM)
   and Lumina 2 (8 GB text encoder, prompt-length-dependent export) stay on CPU;
   other models stay on CPU under Automatic. Chat's Automatic uses the llama.cpp CPU build there (6.8
   against Vulkan's 3.8 tokens/s for Qwen3.5-4B), and Kokoro runs on audio.cpp
   Vulkan at twice real time.
9. **Untested:** NVIDIA CUDA, Intel XPU (Arc, Core Ultra), runtime install actions
   (`/api/v1/hardware/install`), FLUX.2 Klein 9B (requires a user Hugging Face token
   saved under **Settings → Connections & Keys → Hugging Face token** with licence
   accepted).
10. **Structured values without an editor:** none that change the result. A
    canvas's last upstream value, a camera preview's view and a 3D viewport are
    editor state (`comfy_templates.INTERNAL_WIDGETS`); the painter masks in Anima
    inpainting and InfiniteTalk take the Editor's mask. Crop regions are drawn on
    the area a template's crops span, since the real source size is known only when
    it runs.
11. **Live checks still open:** a layout and palette edit (Ming) and crops on a real Pixal3D
    source (neither model is installed on the test PC); SenseNova U1.6 with the GPU
    free (it ran with 15 GB of VRAM held by another program, so it spilled into
    system RAM). Native Windows DPI, file drops, dialogs and window behaviour stay
    on a separate checklist.
12. **Branches decided by non-literal logic** (a math expression or text match picks
    the branch) cannot be gated from the graph, so their settings always show.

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
  `.github/assets` render without overlapping text. After a change to the Images page add
  `--app http://127.0.0.1:<port>`: it redraws `workspace.svg` from that running RF.
- **Dead-code removal:** check for names built at runtime before deleting code that
  looks unused; `depth_utilities._module` imports `utility_<kind>` by a computed name,
  and ComfyUI calls `send_sync`, `queue_updated` and `send_progress_text` on RF's server
  stand-in. Import every module afterwards and run the affected feature.
- **Docs:** describe the current state only (what it is, how to use, test and update
  it), never history. Update the doc for every change.
