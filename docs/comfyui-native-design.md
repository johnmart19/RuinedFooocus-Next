# ComfyUI-native design

RuinedFooocus (RF) runs every image model through ComfyUI's own official
workflow templates. RF adds the interface (Create, Editor, Gallery, Chat),
prompt tools, downloads and the API; it does not keep its own per-model
knowledge. When ComfyUI or its template package updates, new models, sizes,
steps and options appear in RF without RF changes.

## Sources of truth

| Question                                                      | Answered by                                                                                                                               | Updated by                        |
| ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| What models and tasks exist                                   | `comfyui_workflow_templates` index (open-source image templates, their tags)                                                              | ComfyUI template package update   |
| Which files a task needs, where they go, their URLs and sizes | the template's model list (`properties.models`) and Hugging Face file sizes                                                               | template package update           |
| What class a model file is                                    | ComfyUI's model detector (`comfy.model_detection`) on the file header: local files, Hugging Face and Civitai files via two range requests | ComfyUI update                    |
| Which templates a model can run                               | the class map (`template_classes`): each template's model file classified by ComfyUI, regenerated when ComfyUI or the templates change    | automatic                         |
| Sizes, steps, CFG, sampler, scheduler                         | the template's own nodes (canvas, ResolutionSelector, sampler, scheduler)                                                                 | template package update           |
| UI options for a model                                        | the template's exposed inputs and its model-specific nodes, typed by ComfyUI's node schemas                                               | template package / ComfyUI update |
| Whether a model is supported                                  | ComfyUI has a model class for it and ships an image template for that class                                                               | automatic                         |

RF keeps no per-family tables of sizes, steps, encoders or options. Publisher
sizes from a model's own Civitai or Hugging Face page are added after
ComfyUI's.

## Tasks

Templates are grouped by the task tags ComfyUI gives them. RF shows a task
when at least one open-source image template carries its tag:

Text to image · Image edit · Style reference · Character reference ·
Inpainting · Outpainting · ControlNet · Relight · Layer decompose ·
Image upscale · Remove background · and any new tag ComfyUI adds.

Create runs the Text to image task. The Editor's **ComfyUI workflow** action
offers every workflow the chosen model's class has that takes the current
image (edit, style reference, inpainting, ControlNet, background removal...)
plus every image tool workflow (upscale, background removal, depth,
segmentation...), each with its own options. Tool workflows run as ComfyUI
ships them, with their own model files. A model with no Image edit template
edits through its Style reference template.

In the Editor:

- A painted mask reaches the workflow the way it reads masks: a mask file for
  ComfyUI's Painter node, or transparency on the source image for workflows
  that use the image loader's mask. Outside the painted area the result is the
  source image (RF composites it back when the workflow does not), and the
  result is scaled to the source image's size.
- When a workflow saves several images (a raw sample and its composite), the
  result is the one no other saved image is built from; previews of
  intermediate images (Canny maps, masks) are not results.
- A workflow that takes several images shows a slot for each extra one.
- A workflow is "installed" when every file its default graph loads is present;
  otherwise its missing files download on the first run.

## Model browser (Models → Download → Recommended)

- Pick a task: the templates for it, with picture, title, total size and how
  much is still missing.
- Each template shows its files (folder, size, installed or not) and an
  estimated VRAM need: the largest model file loaded at once plus working
  memory at the template's canvas, compared with this PC's VRAM (**Fits on the GPU** or
  **Uses system RAM, slower**).
- **Download** queues every missing file (hash-checked, shared with other
  templates that use it). **Use this model** opens its workspace with that model
  and workflow selected.
- The template's options (magic prompt, turbo mode, style strength, prompt
  enhancement, Snapback…) are listed, and appear under **Model options** and **Advanced
  model options** in the workspace, or in the Editor, when the model is chosen.

A template file in a ComfyUI model folder RF has no setting for (frame
interpolation, folders later releases add) downloads to `models/<folder>`, which
RF registers with ComfyUI at startup (`comfy_template_catalogue._folder`,
`model_paths.register_image_model_paths`).

Civitai and Hugging Face models are classified by ComfyUI the same way and
run on the templates of their class; a Civitai API key (Settings → Connections & Keys) lets RF download files Civitai serves only to signed-in users.

## Running a job

1. The request names a model file and a task.
2. RF picks the class's template for the task (most used, matching the number
   of source images).
3. RF fills the template's inputs: prompt, seed, size, sampling (the template's
   own unless the user chose Own settings), the user's option choices, source
   images and masks.
4. RF adds only what ComfyUI templates have no node for: user LoRAs, styles
   and wildcards in the prompt, automatic upscale after decoding, Hires fix.
5. Missing files are downloaded first; ComfyUI's executor runs the graph.

For the first Qwen Image Edit (`TextEncodeQwenImageEdit`), RF scales the reference picture
to 1 megapixel (`ImageScaleToTotalPixels`, lanczos, 8-pixel step) before `VAEEncode`
(`_draw_at_the_reference_size`): the model reads its picture at 1 megapixel, so encoding
the unscaled picture zoomed in on small inputs and ran large photos at full resolution.

### Same values as ComfyUI's page

RF turns a workflow file into a job as ComfyUI's page does. What decides a value:

- A value set on a subgraph node replaces what the nodes inside were left with
  (`widgets_values_named`, or `widgets_values` in the order of the subgraph's inputs); the
  outermost subgraph wins. Older files keep the values inside only.
- Named values are read by name: by position they shift when ComfyUI adds an input.
- Before a job runs, `workflow_templates.complete` fills in a node's defaults and tells a
  Custom Combo the place of its choice.
- `comfy_templates.OWN_DEFAULTS` lists where RF starts with another value, and why.

After a ComfyUI or template update, compare with the original: start the pinned ComfyUI with
`--cpu --offline --base-directory <empty folder>`, load every template in its page with
`app.loadGraphData` and compare `app.graphToPrompt()` with `workflow_templates.load`. Seeds,
`SaveImageAdvanced` (RF saves the pictures itself) and renumbered nodes may differ. Then put
every template and every option through `workflow_runner.validation_errors`.

## Updating

ComfyUI, ComfyUI-GGUF and the template package follow the update channel set
in Settings (latest stable release by default). After an update RF rebuilds
the class map in the background when the backend starts; nothing else needs
editing. `tools/update_template_classes.py` refreshes the bundled copy
(`resources/comfy_template_classes.json`) for a release.

## Moving off RF's own data

RF keeps no per-family model data for things ComfyUI ships:

- Family: the detector's class. Sizes and sampling: the class's template.
- Whether a model samples without CFG: BasicGuider in its text-to-image template.
- Qwen Image Layered: ComfyUI's header detection.
- Text encoder and VAE: the template's own files when installed. A file you
  chose, or one built into the checkpoint, takes their place; RF's automatic
  choice is used when a family defines legacy component slots and the template's
  file is missing, and classes with no RF slot table read their encoder and VAE
  inventory and download URLs directly from their primary ComfyUI template.
- Model admission, inbox sorting and Civitai/HF family matching: accept every
  non-retired ComfyUI template class alongside legacy RF families.
- Model in a workflow: the selected checkpoint stands in for the class's base
  model; a workflow built on a dedicated variant (Qwen Image Edit, Flux Fill)
  keeps that variant.
- Guidance, scheduled-LoRA and edit capabilities: derived from the class's ComfyUI
  templates (VAE/pixel-space, shift node, model-specific patches, CLIP loaders, and
  image-edit/reference nodes or tags).

Still to remove as the browser replaces them: the bundled catalogue and its
model registry (`resources/model_catalogue`, `resources/model_metadata`).

## audio.cpp (text to speech and other audio models)

[audio.cpp](https://github.com/0xShug0/audio.cpp) runs audio models ComfyUI does
not (`ruinedfooocus/backends/audiocpp/`):

- **Runtime:** **Models → Download → Audio → audio.cpp → Install** downloads audio.cpp's latest
  official release for the PC (Vulkan build for AMD and Intel GPUs, found in the
  PCI scan even when PyTorch runs on the CPU, CUDA build with its CUDA runtime
  for NVIDIA: CUDA 13.3 for RTX 30, 40 and 50 from driver 580 and for GTX 16 and RTX 20 from
  driver 610, else CUDA 12.4, and Vulkan when neither fits; on Linux audio.cpp has no CUDA
  build, so NVIDIA GPUs run the Vulkan one; otherwise CPU),
  checks each archive against
  GitHub's SHA-256 digest, and unpacks it under `repositories/audio.cpp/<tag>/`.
  **Update** installs a newer release the same way. On AMD the release's ROCm
  test build runs with RF's own ROCm 10.2 libraries but was slower than Vulkan on
  an RX 7900 XTX (30 s of music 2.2 s against 1.4 s, speech 2.6 s against 2.0 s,
  models loaded), so Vulkan stays the AMD choice.
- **Models:** read from the release's own `model_specs/*.json`: each family's
  description, category (text to speech, music, voice conversion, audio tools,
  speech recognition, speech analysis), tasks, request options and packages. A
  package's files download from its Hugging Face repository into
  `models/audio/audio_cpp/<target folder>` (or the legacy `models/audio_cpp/` when
  already present; a saved Hugging Face token is used for gated ones). New models
  arrive with audio.cpp releases.
- **Tasks:** all 18 spec task names have a place (`models.TASKS`), routed by the
  server's own task codes (audio.cpp `task_vocabulary.cpp`: `clone`→`clon`,
  `music`/`sfx`/`edit`→`gen`, `design`→`vdes`, `classify`→`cls`, `wake_word`→`wake`,
  others unchanged). **Audio → Generate** runs `tts`, `design`, `music`, `sfx`; the
  Editor's audio tools run `clone` (the open clip is the voice), `edit`, `sep`
  (one result per stem), `vc`/`svc` (target voice clip), `s2s`, `asr`, `align`
  (transcript in the prompt box), `diar`, `vad`, `classify`, `wake_word`, `turn`
  (timed text results), `midi` (`.mid` results) and Talking Video (below); `asr`,
  `diar`, `vad` and `classify` also run on a video's sound. Every package is
  registered per task it runs as `<package>@<task>`. Only tasks that read a source
  get one; a prompt-only task ignores input media a draft still carries.
- **Variants:** a package runs its variant's tasks where audio.cpp decides them from
  the weights' config (`VARIANT_TASKS`: Qwen3-TTS Base → clone, CustomVoice → tts,
  VoiceDesign → design; M5-TTS VoiceClone/CustomVoice; FireRedTTS3 Base/Instruct)
  or from separate checkpoints (SoulX-Singer SVS → music, SVC → svc; Irodori-TTS
  500M v3, which has no caption weights → tts and clone, not design).
  Component packages (AuK VAE/Qwen, F5-TTS Vocos, YuE2 VAE; `COMPONENTS`) are listed
  as parts, not models.
- **Talking Video:** LatentSync, LiveAvatar, SoulX FlashHead, TalkingHead and Ditto
  declare their speech-to-portrait task as `sfx` (`VIDEO_OUTPUT_FAMILIES`,
  `rf_task`); RF runs it in the Editor as `talking`: driving audio plus a portrait
  image or video. They return `custom` artifacts of raw `rgb24` frames with
  `width`, `height`, `frames` and `fps` in their meta (FlashHead in chunks with a
  `chunk_index`). `server.save_video` joins the chunks in order, pads odd sizes for
  H.264, encodes an MP4 at the reported rate and adds the driving audio as AAC, cut
  at the video's end; a frame buffer of the wrong size is refused and leaves no
  file. Portrait paths typed as plain text are file pickers; "provide this or
  reference_video_file" pairs need one of the two; LatentSync's "Requires FFmpeg on
  PATH" is checked before queuing.
- **Model files:** the server loads each package's own GGUF (a folder holding
  several precisions is ambiguous to audio.cpp); families that name their model
  file (`model_gguf`: AuK, split YuE2, LFM2) load their folder with that option
  set. YuE2 RS-FTW loads its single GGUF directly and uses the embedded weights.
  Split YuE2 3B automatically prepares the separately published F16 VAE for
  online jobs, reusing any shared sidecars already on disk. AuK prepares its
  Qwen conditioner and VAE the same way. Its Base and Flash packages select
  their matching configuration. LFM2 binds all four files to the selected
  precision. LFM3, Nemotron Transcribe, MiniMax H3 and Zonos 2/3 use an exact
  backbone path and let their native loaders find the declared sibling files.
  Explicit VAD chunking and Qwen3-ASR automatic timestamp chunking prepare
  FireRed VAD when the default Silero file is missing from the runtime and the
  user has left the VAD picker on its default.
- **Options:** request options keep the spec's types, ranges, presets and
  `required` flags, plus limits a spec states only in words ("Must be finite and
  positive", "in (0, 1]"; `_limits`). User-facing session options
  (`audiocpp_session`), adapters (`audiocpp_adapters`) and request options
  (`audiocpp`) are separate groups; a session change reloads that model, a request
  change does not. Ten families declare a setting in both scopes (Sortformer,
  ZipVoice, MioTTS...): both stay separate controls, labelled "(this run)" and
  "(model default)", and the UI keys every control by scope and target, never by
  name alone. Technical session settings (arenas, kernels, weight storage,
  caches) keep audio.cpp's defaults; options only a streaming run reads are left
  out (`streaming_only`; RF sets the stream itself). Options with no effect are
  left out too: ones the spec says are always ignored (`always_ignored`: Stable
  Audio `max_batch`, Granite `language`), the spec's text fallback for a task with
  a text box (RF always sends the text), and init/inpaint/`audio_input` settings
  for a task without input audio. The language picker appears only when the
  family lists more than one language, or for alignment, which must send it.
  Session and load keys are sent as `<family>.<name>`, the form the server reads.
  Only values the user set are sent; an option with `requires` (adapter strength,
  rank) is shown and sent only while what it needs is set.
- **Labels:** option names become words (`option_label`: units such as "(s)",
  "ID", "length"); Kokoro voices read "Heart · American English, female
  (af_heart)"; language codes show their name with the code kept; free-text
  language options suggest the family's codes. Controls are grouped as **This
  run**, **Adapter** and **Model settings** (the last reloads the model).
- **Files:** `path`/`audio_path`/`path_list` options are classified by what the
  spec says they hold (`file_purpose`): media (audio, video, image: the media
  upload, audio converted to WAV), data files with the extensions the description
  names (`.npy`, `.safetensors`, `.pth`/`.pt`, `.index`, CSV, JSON, raw float32;
  uploaded through `POST /api/v1/audio-cpp/files`, which accepts only that option's
  types and checks the file's header), and exports (`export_*`: a switch; RF picks
  a path in outputs). Path lists take several files. Data a model returns besides
  its result (speaker probabilities, embeddings) is saved in outputs and named with
  the result.
- **Dependencies:** a model that loads another (Qwen3-ASR's `forced_aligner_path`
  for timestamps, `vad_model_path` for VAD chunking) gets a picker of installed
  models of that task; an option whose spec says it "requires" one is checked
  before queuing.
- **Adapters** (`models.adapter_slots`): each spec slot (`lora`, YuE2
  `ar_lora`/`nar_lora`, VibeVoice's session slot) is a picker plus strength, with
  the spec's limits, listing `models/audio/audio_cpp/loras/<family>/` (image LoRAs never
  reach audio.cpp). Most families take weight files (`.safetensors`, `.pt`,
  `.pth`, `.bin`, `.ckpt`). Fish Drama 3 takes tower adapters: a folder with
  `adapter.json` (format `drama3-tower-qkv-o-v1`, rank 1–64, alpha in (0, 256],
  the weights' SHA-256) and `adapter.safetensors`; a folder that fails those
  checks is listed with its problem and refused. None runs the base model.
  - **Fixed:** the adapter is loaded with the session (`lora`, `lora_scale`,
    `lora_max_rank`); choosing another reloads the model.
  - **Switching** (a slot whose spec also has a session `<slot>_root` and a request
    `<slot>_id`, Drama 3 since v0.9.9): RF fills
    `loras/<family>/.by-digest/<sha256 of adapter.json>` with the valid adapters,
    loads the session once in streaming mode with `lora_root` and a rank limit
    (the largest installed rank unless set), and sends the chosen adapter's digest
    as `options.lora_id` per request; None sends no id and runs the base model.
    Changing adapters reuses the loaded session. Fixed and switching are mutually
    exclusive: the switch chooses which.
  - **Runtime:** controls come from the installed release's spec only. Drama 3
    has its slot since v0.9.9; the switch ran on the GPU with made-up adapters (A, B,
    A, None in one session), not with a trained one.
- **Streaming** (`models.streams`: `tts`, `design`, `clone` of families with a
  streaming mode): the server config gets a second, streaming-mode entry per
  model (`<id>+stream`). With **Play while generating** on (default), the job runs
  through `/v1/tasks/stream` (SSE); each audio event goes to the page as
  `job.audio` and plays gaplessly (`frontend/src/lib/streamPlayer.ts`) while the
  full clip is saved at the end. Stop closes the stream; the server stops within
  an event or two and the job ends cancelled.
- **Language:** a model that finds the spoken language keeps **Auto**
  (`LANGUAGE_FINDERS`); one that needs it named starts with the page's language and
  sends it. Families without a language option show one only when they read the
  request's language field (`LANGUAGE_READERS`).
- **Compare Voices** (`redimnet`, `wespeaker`): RF runs the speaker encoder on both
  recordings (their first 30 s) and answers from the cosine similarity
  (`SAME_VOICE`). A family whose tasks RF does not run is not listed.
- **Verified:** `audiocpp-verification.json` names the GPU maker, builds and families
  RF ran; elsewhere Models says they are expected to work, not tested.
- **Results:** `/v1/audio/speech` for `tts`, `/v1/tasks/run` for the rest. Words,
  segments and speaker turns become timed text in the panel and job `details`
  (rows with a time range and a speaker chip); classification scores read
  "label — 65.3%", turn detection "End of turn: yes (98.9%)", and a detector that
  finds nothing says "Nothing found in this clip." Speech analysis input is
  resampled to 16 kHz mono (the VAD models require it). A seed is sent only to
  families whose spec declares one, within signed 32-bit range.
  MIDI results are listed in the Library under Audio, with their length read from
  the tempo map.
- **Checks before queuing** (`_check_audiocpp_job`, and again when the job starts,
  `models.validate`): the runtime is not being updated; the package is known,
  installed and runs the task (`eligibility`); every option is one the model has
  (an unknown one says it may come from an older preset); values have the right
  type, are finite and within limits; required values, sources, voice clips,
  files (still there, inside the allowed folders, the right type), installed
  adapters and dependencies.
- **Installs:** `models.install` checks the repository has every file first (a
  spec can name an unpublished file: Chatterbox Turbo F16), streams each file into
  a staging folder with byte progress and a cancel that stops mid-file, then moves
  them into place; a file a sibling package already has is reused, and if a move
  fails the files already moved are taken back out. One install per package runs
  at a time. Models follows downloads from the server's state, so leaving the page
  doesn't lose them. Removing a package keeps files other installed packages use;
  neither removal nor a runtime update runs while an audio.cpp job is running.
- **Coverage:** `tools/audiocpp_coverage.py` reads the installed release's specs,
  simulates every package as installed, serializes each routed package/task's real
  Create config or Editor row, generates cases (defaults, each option set, zero and
  false, invalid values, a stale preset option), builds their payloads with the
  frontend's own code (`tools/audiocpp_payloads.ts`, Node) and sends each through
  the backend preflight. It fails on any payload with values outside their scope or
  missing, a valid case refused, an invalid value accepted, or a page that accepts
  what the backend refuses. Oracles RF does not produce check the same cases:
  each request against the raw spec JSON and the server's own OpenAPI request
  schema (`tests/fixtures/audiocpp_openapi_<release>.json`); each case also runs
  through the real pipeline against a stand-in server, capturing the HTTP bodies
  and the model config built by `server._entry` (adapter values must reach the
  native session config). Page flows cover clearing options, switching models
  with incompatible saved settings and preset/Gallery reuse round trips;
  `--specs <folder>` runs everything against another spec set (audio.cpp main);
  `--part 1/8` checks a share of the families, so all parts can run at once.
  Evidence is counted separately: frontend payloads, backend preflight, executed
  pipeline runs, task-type pipeline tests and live GPU runs (with revision,
  runtime and date).
- **Two models in one job** (`models._own_options`, carried out by the pipeline and
  never sent to audio.cpp; shown when the second model is installed):
  `keep_closest` clones 2, 3 or 5 times and a speaker encoder (WeSpeaker, ReDimNet)
  keeps the recording most similar to the voice; `render_with` hands ACE Music's
  semantic codes to YuE2. These follow audio.cpp's `verified_voice_cloning` and
  `ace_music_yue2` pipelines.
- **Subtitles** (`frontend/src/lib/subtitles.ts`): cues from a transcript's word
  times, else its segments or speaker turns, saved as SRT or WebVTT.
- **Runtime:** with `--cpu` or the global CPU setting audio.cpp runs on its CPU
  backend, with a thread per core; a CPU choice for images alone (including Automatic on an Intel iGPU
  without XPU) leaves it on its GPU build. RF frees ComfyUI's
  VRAM before an audio.cpp job and stops the server before other GPU work.
  eSpeak-ng (for Kokoro and other phonemizing models) comes from `espeakng-loader`.

## Mesh tools (GPU) and Sculta

The Editor's 3D mesh tools (`features/image_processing/mesh_tools.py` lists them in
`/api/v1/editor/media-workflows?kind=3d`):

- **`mesh:decimate`, `mesh:unwrap`, `mesh:render`** are queued jobs
  (`checkpoint: "mesh:<tool>"`, options in the `mesh_tools` group, source in
  `media_model`) run by `features/generation/mesh_tools_pipeline.py` as a graph of
  ComfyUI's own mesh nodes on its torch device. Optimize: `WeldVertices` →
  `FillHoles` → (`RemeshMesh` solid) → `DecimateMesh` (either by percentage or an
  explicit `target_triangles` budget) → `UnwrapMesh`, then the original is rendered
  from ten cameras (`CreateCameraOrbit`, `RenderMesh` with its mask) and projected
  onto the new UVs (`BakeTextureFromViews`) for base colour and, when the source has
  an ORM map, metallic and roughness (`MeshTextureToImage` supplies them as render
  textures; constant metallic/roughness channels are detected directly from the
  source ORM image via `pbr_channel_constants` and replaced with a constant
  `EmptyImage`, cutting optimize time by ~39%); `BakeNormalMapFromMesh` and
  `BakeAmbientOcclusion` bake the dense original's detail. Base colour and the
  normal map use the chosen resolution; metallic, roughness and AO (32 rays) bake at
  up to 1024, which carry little fine detail; `ApplyTextureToMesh` →
  `MeshSmoothNormals` (`crease_angle` defaults to `180°` when baking so vertex
  normals match the smooth normal baker without hard shading ridges, or `35°` for
  unbaked shape-only meshes) → `SaveGLB`, followed by `finalize_game_glb` which
  grounds the pivot at bottom-center (`Y = 0`), optionally scales to a real-world
  `height_m`, sets `doubleSided: false` on closed watertight meshes, and strips
  internal ComfyUI prompt metadata. Untextured sources get a neutral base colour;
  untextured saves get a non-metallic clay material (`clay_material`), since Save
  GLB writes a fully metallic grey. Shape-only unwraps drop the stale texture
  (`strip_textures`). The four-view render is stitched 2 × 2 in RF. Every node these
  graphs use is in `backends/comfy/required_nodes.py`.
- **Engine order:** ComfyUI on the GPU; on a failure, Sculta when the request is one
  Sculta can do (shape only, clay render, within its limits), else the error. Without
  a GPU, Sculta for such requests and ComfyUI on the CPU for the rest. A stopped job
  never falls back. The sidecar's `image_engine` records which engine ran.
- **Around a 3D generation from one picture** (`features/generation/mesh_picture.py`, options
  `rf.mesh_prepare`, `rf.mesh_sides` and `rf.mesh_colours`): the template's own background remover cuts out the
  figure; `ink_share` tells a drawing from a render or photo by the dark contour along the
  figure's light edges (drawings from 0.93, renders to 0.73), limit `INK`; FLUX.2 Klein redraws a drawing as a figurine and `in_colours_of` gives it the drawing's
  colours on an even square ground. The figurine only gives the shape; the paint is the drawing
  itself (`as_drawn`), so the face stays the character's own. With `rf.mesh_sides` on (the default only for the multi-view template: measured on two
  figures, one picture came as close to the real model as four real views, and drawn sides tore
  arms and coats), or when the picture itself shows the back, `other_sides` lets Klein draw the
  missing sides of a character; when `_wrong_sides` finds nothing wrong, the job runs the multi-view workflow
  (`MULTI_VIEW`) with the installed multi-view model instead, as for a turnaround, of which each
  side is prepared on its own (`prepared_views`: front, side, back; the other side is
  mirrored). Afterwards `mesh_paint.py` finds each side's camera by comparing outlines and bakes
  the picture and a marker onto the texture (`BakeTextureFromViews`): the marker tells how much
  of the picture arrived at each spot. `agreeing` lays a picture on only where the model has
  the same thing: strict beside depth edges and where the view grazes the surface, lenient on
  wide surfaces that face it (`SAME_THING`, `SAME_SIDE`, `SAME_GRAZED`). The overlap teaches how to correct what no picture shows.
  Last, `mesh_upright.py` turns a leaning figure upright. A failed step is logged (`[3D] ...`) and left out;
  the model is always kept. `mesh:paint` runs the second half alone.
- **File size:** `core/mesh_compact.py` stores textures as JPEG (quality 93, full colour
  resolution; part of glTF itself, no extension), metal, roughness and shadow at 2K. 3D quality
  Best and tools run on its files keep PNG. Shapes are not compressed: Draco and meshopt are not
  read by every program.
- **`mesh:decimate`, `mesh:unwrap`:** `RFTextureFromMesh` (`backends/comfy/mesh_nodes.py`) looks
  up each texel's nearest spot on the original that faces the same way. Pictures of the model
  from outside would miss what no camera sees and hold a face in 200 pixels.
- **`mesh:face`** compares the painted head with what the image model drew (`is_worse`: a face is
  found, no dark lines that nobody drew, `CRACKS`) and keeps the model when it got worse.
- **Front and back in one picture** (`turnaround.front_and_back`): only the side is drawn. Which
  sides the shape is built from can be set for tests with the option `rf.mesh_views` ("front
  back", or "front front left back right" to count the front twice; `RFFrontViews`).
- **Loose pieces** (`backends/comfy/mesh_nodes.py`, `RFKeepFigure`): Pixal3D sometimes fills
  points at the edge of its cube with nothing in the picture there. Pieces that are apart from
  the figure and lie outside its outline are removed before the fine shape is made. `use_seed`
  gives every sampler of a 3D workflow the job's seed.
- **`mesh:rig`** (`features/generation/mesh_rig.py`) runs on the CPU (10 s for
  700,000 triangles, 40 s for 2 million): grounds the character at `Y = 0` and scales to `height_m` (default
  `1.65 m`), detects 19 humanoid joints (`Hips`, `Spine`, `Chest`, `Neck`, `Head`,
  and mirrored `Shoulder`/`UpperArm`/`LowerArm`/`Hand`/`UpperLeg`/`LowerLeg`/`Foot`)
  adapting to T-pose, A-pose or standing silhouettes, computes UV-seam-consistent
  geodesic + Laplacian-smoothed skin weights on position-welded vertices, and writes
  a standard glTF 2.0 `skin` (`JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`) ready
  to pose and animate in Blender, Godot, Unity and Unreal.
- **`sculta:inspect`, `sculta:export`** run Sculta directly (`/api/v1/sculta/run`,
  no queue; milliseconds).

[Sculta](https://github.com/wrong-nebula/sculta) (GPL-3.0-or-later) is a CPU program
RF runs, not a library it links (pure Rust, no GPU or threads):

- **Runtime** (`backends/sculta/runtime.py`): the CLI archive for the OS from the
  latest release, checked against GitHub's asset digest and the release's `.sha256`
  file (they must agree), unpacked under `repositories/sculta/<tag>/`, recorded in
  `repositories/sculta/installed.json`. `GET /api/v1/sculta` reports it;
  `POST /api/v1/sculta/runtime/install` installs or updates it in the background.
- **Runs** (`backends/sculta/runner.py`): one at a time, stoppable
  (`POST /api/v1/sculta/runs/{id}/cancel`), 10-minute limit. The source is copied
  into a temporary folder, Sculta runs there with `--fs-root .` and `--no-strict`
  (image-to-3D meshes are rarely closed), and results move to the outputs folder with
  a `<file>.json` sidecar, then into the Library index. STEP results get a Library
  picture from Sculta's own render.
- **Limits:** 32 MB and 200,000 triangles per import
  (`crates/sculta-core/src/import.rs`), checked before a run; decimate drops UVs and
  textures; unwrapping a dense non-manifold mesh can take many minutes.
- **MCP:** RF exposes its own MCP server at `/mcp` and Chat offers image, video, 3D and audio
  tools; Sculta's separate MCP server (`sculta-mcp`, in the same archive) is not wired into
  RF or Chat.

## Media (Video, Audio, 3D)

Video, audio and 3D models run through ComfyUI's official workflow templates the same
way image models run through image templates.

### What decides a workflow's media

- **Kind** comes from the template's save node, read from the data type ComfyUI's
  node takes (`workflow_templates.output_kind`): `VIDEO` (SaveVideo), frames with a
  frame rate (SaveWEBM, SaveAnimatedWEBP) → video; `AUDIO` (SaveAudio*) → audio;
  `MESH` or `FILE_3D*` (SaveGLB, Save3D*) → 3D; image savers → image. A new ComfyUI
  save node of a known type needs no RF change. `Preview*` nodes and text previews are
  not results.
- **Runnable** (`comfy_templates.media_loader_specs`, `media_inputs`): RF fills
  prompts/tags, seed, size, video length/frame rate, audio duration, and up to one
  uploaded image (`LoadImage`/`LoadImageMask`), video (`LoadVideo.file`), and/or
  audio (`LoadAudio.audio`) input. Templates requiring multiple images of one media
  kind are not run in Create yet.
- **Admission** (`image_scope.runs_media`): any ComfyUI class with a runnable image,
  video, audio, or 3D template is accepted in Create, the component inventory and
  checkpoint checks; the fixed `_RETIRED_FAMILIES` list is the fallback while ComfyUI
  is not loaded.

### Running

- The model's template is the one that ships its file, else its class's most used
  template that starts from a prompt (`template_for`). With a start image Create
  picks a template that takes one (`media_template_for`). Wan 2.2 TI2V ships its
  image input bypassed; a given image switches it on (`workflow(id, with_image=True)`),
  so one template makes text-to-video and image-to-video, as ComfyUI intends.
- Width, height, length (`video_length`, in frames) and frame rate
  (`video_frame_rate`, set on every literal `fps`/`frame_rate` in the graph) bind to
  the template's own nodes; video latents (`Wan22ImageToVideoLatent`, ...) count as
  the canvas. Steps, CFG, sampler and options work as for images.
- Hires fix and automatic upscale are skipped for video. LoRAs apply as for images.
- Video is decoded by `RFVideoDecode` (`rf_nodes.py`), which picks the largest piece the
  free VRAM holds when it runs: the whole clip, 1024 or 768 px tiles, else 512 px tiles
  with 16 frames at a time. On Windows the driver pages an overflow into shared memory
  instead of raising the out-of-memory error that makes ComfyUI tile, so the size has to
  be right beforehand. SeedVR2 keeps `VAEDecodeTiled`.
- On AMD, PyTorch unfolds 3D convolutions into very large buffers.
  `comfy_compat.configure_rocm_conv3d` computes them as sums of 2D convolutions with the
  same result, and `configure_rocm_attention` splits long attention into parts of about
  50 ms, so the desktop stays responsive while a job runs.
- **Edit models.** One ComfyUI class covers Qwen Image and Qwen Image Edit, so the file
  decides: `comfy_templates.edit_only` reads the name (`edit`, `kontext`, `layered`,
  `hidream_e1`), Qwen Edit 2511's mark in its weights, or a class without a text-to-image
  template. Those models are listed on Edit & Inpaint, not on Generate, and only with
  workflows made for them. A video model that needs a video (RelayVSR) is listed on
  **Edit** only. FLUX.2 Klein, OmniGen2, MOSS and MiniMax H3 do both and stay on both.
- **Turbo.** `speed_loras.SPEED_LORAS` lists a model's speed LoRA with its steps and CFG
  (Wan 2.2 5B: 4 steps, CFG 1). Create shows a Turbo switch, or a download button when
  the LoRA isn't installed, and Chat uses it by itself. Add a row there for another model.
- When a video decode node starts, the runner frees every loaded model
  (`comfy_templates.free_before`, `workflow_runner.run(free_before=...)`). The
  diffusion model is finished by then; left loaded, ComfyUI's dynamic VRAM keeps it
  and streams the VAE's weights in for every tile, paging ~2.6 GB into system RAM.
  With Wan 2.2 5B at 1280×704 and 25 frames, decoding takes ~14 s instead of ~80 s,
  and the next run samples no slower.
- `workflow_runner.run` returns the files ComfyUI's save nodes report (`images`,
  `audio`, `3d`); a video result is a `media_files.MediaResult`.

### Outputs and metadata

- The MP4 (or WebM) ComfyUI wrote moves into the dated outputs folder with RF's
  file name. Its settings are stored beside it in `<file>.json`
  (`core/media_files.py`), the same JSON a PNG keeps in `parameters`: prompt, seed,
  template, options, `comfy_media`, size, `video_length`, `video_frame_rate`,
  duration, and the start image's path. Deleting the video in Gallery deletes the
  sidecar. **Reuse setup** reads the sidecar like PNG settings and restores the
  model, workflow, prompt, seed, size, length, frame rate and the start image (while
  that file still exists).
- The Library indexes `.mp4`, `.webm`, `.mov` and `.mkv`, reads size and length with
  PyAV (a ComfyUI dependency) and the settings from the sidecar. A video's
  thumbnail is its first frame, cached in `cache/video-posters`.

### Interface

- **Create:** the Images, Video, 3D and Audio workspaces each list their own models (`/bootstrap` gives each
  checkpoint a `kind`). `/generation/model-config` → `media` gives the template's
  length, frame rate and duration (defaults and ranges) and `inputs`, the Create
  inputs the template takes (`positive`, `negative`, `width`, `steps`, `cfg`...).
  Create shows only those: Size needs `width`, the prompt box `positive`, the
  negative prompt `negative`; Styles show for prompted images and videos; Upscale,
  Hires fix, PNG settings, output formats, native guidance and **From image** tools are for
  still images; Prompt tools need a prompt. A 3D template's frame rate (its
  turntable preview) is not offered. Before the first result the stage says what
  to write, offers example prompts and asks for the start files (`StageStart.tsx`); results play in the stage (video player, waveform
  player, 3D viewer).
- **Template options** (`comfy_templates.options`) leave out ComfyUI plumbing
  (filename prefixes, `Load*` file names) and every widget a main control already
  sets (the prompt, e.g. ACE Step's `tags`; length; each frame rate). Free text a
  text encoder takes besides the prompt (ACE Step's lyrics) is a main option; the
  other model-node settings, and main ones named after a model's inner workings
  (`expertOptions.ts`), are under Advanced model options. One control renders them in Create and
  the Editor (`components/templates/TemplateOptionField.tsx`), grouped under their
  node's name when a node has several (`lib/optionSections.ts`).
  - **Where a value is written** is separate from where it is shown: a promoted
    template input is written through its control, any other node's setting
    (`node_input`, named `<node>.<widget>`) straight to that node, whichever panel
    shows it. A label matches an API value only when no option has that exact name
    and no other option shares the label.
  - **Which settings are listed.** Each option names the switch and choice states
    it needs, read from the graph: `requires` (one of, `[{template, key, value}]`)
    for a node a switch turns on, `requires_all` (all of) for a node a switch turns
    off, one a pair of switches reaches, and a dynamic choice's own inputs. The page
    reads an untouched control as its default (`effectiveReader`), and uses that
    one reading for what it shows, validates, counts in a section badge and sends;
    it sends only values set among the settings shown. Conditions on controls the
    user does not see are dropped. Nodes no switch reaches
    (bypassed or unused branches), routing nodes (math expressions, regex and JSON
    extraction, list and batch picks, solid masks) and save-node formats (RF saves
    every result itself) are not listed. A switch node's switch is listed though
    (prompt enhance on or off, a speed LoRA on or off), named by the author's node
    title, or by what each side uses when untitled. Two inputs of one template with the same
    label are numbered ("Model Sampling SD3: shift 1/2") and never merged. Across a
    model's mode templates (Automatic), settings are one control only when label,
    kind, default, choices, limits and the settings they depend on all match;
    otherwise each keeps its own control named by mode ("Prompt enhance (Text to
    image)" on, "Prompt enhance (Edit)" off for Krea 2), and so does anything that
    depends on a switch kept apart.
  - **The selected workflow** goes with every request for the model's config: a
    sampling edit returns that workflow's options (`templates.picked` says which),
    and the page drops a response for an earlier model or workflow and fetches
    again.
  - **Reuse** of a saved result replaces the whole job (workflow, options,
    LoRAs, sources, controls, hires, media inputs) and keeps preferences (image
    count, output format, auto negative, preset); a result saved with no options
    ran on defaults. Results save their options even when empty. Picking a model
    from Models or sending a prompt from Chat only sets what it names.
  - **Automatic** asks `POST /generation/route` which workflow a job would run
    (the job's own preparation and rules, without running it) and shows, checks,
    counts and sends only that workflow's settings. Generate waits for sampling
    writes (one ordered queue) and for the current pick's config. One decision
    (`routeDecision` in `lib/workspaceCapabilities.ts`) separates nothing to
    decide, pending, failed, unresolved (a reply without a template, with its
    reason) and chosen; unresolved and failed show and send no workflow settings
    and block Generate.
  - **Kinds.** ComfyUI's dynamic choices (`COMFY_DYNAMICCOMBO_V3`: Ideogram 4's
    photo or art style, a prompt enhancer's sampling mode) are choices whose own
    inputs show only for that choice. Choices nest (SAM3D Body's format, then mesh
    style): a nested input shows while every choice above it holds and one of the
    choices that bring it is picked (openpose and scail both bring a stick radius).
    One sequence applies a run's values in both
    composers (node settings, then promoted controls, then each choice's inputs): the
    picked path, nested choices included, keeps the inputs set for it, gets
    defaults for the rest and loses inactive branches. A choice keyed by a str Enum is matched by the value
    the workflow saves. Custom Combo choices come from the workflow file (Ideogram 4's Mode:
    Quality, Default, Turbo). Colours get a picker. A choice list that mixes text
    and numbers (bit depth: auto, 8, 10) keeps the picked value's type.
- **Structured values** open a large editor over the workspace
  (`components/templates/VisualEditor.tsx`): the settings panel shows a small
  picture and what the setting holds with Edit crops, Edit layout or Edit curves
  (`OptionList` gathers a template's crops and curves). The editor works on a
  copy: Done keeps it, Cancel or Escape drops it, Reset selected or Reset all
  return to the workflow's values. Labels and handles keep a fixed screen size.
  The body is sized from the space between header and footer: two columns when
  wide, two scrolling rows when narrow, Canvas / Properties tabs when short.
  Crops are drawn on the source image when it loads; the template's defaults are
  for its reference sheet, so regions past the source's edges are flagged, can be
  fitted (`fitBoxes`, each axis scaled on its own) and keep Done disabled. Crop
  and layout canvases sit in a `ZoomFrame` (100–600 %, Ctrl + wheel); the canvas
  maps the pointer through `getScreenCTM()`, so zoom needs no other change. A
  video or 3D model's start image counts as the workflow's input image
  (`workflowInputsIssue`), as the job binds `media_image` to it.
  Editors (`components/templates/StructuredFields.tsx`):
  crop regions (BOX: drag or type pixels; a template's crops share one drawing
  area), box layouts (BOXES: draw, move, resize, add and remove boxes on the
  node's canvas, with each box's kind, text, description and colours), tone
  curves (CURVE: drag, add and remove points, drawn as the node's monotone cubic,
  interpolation kept) and palettes (COLORS: up to 16 swatches, ordered). The
  server checks each value's shape and writes lists wrapped. An input several
  choices bring (SAM3D's stick radius) carries each choice's limits and default
  (`variants`); the page and the server use the picked choice's.
- **Converting a template:** a widget is a plain value type, a choice list, a
  multi-type input with a widget (a frame rate that takes FLOAT or INT), or a
  structured value with a default and its own editor (a crop region, bounding
  boxes, a colour palette); each keeps its saved value, and a list value is sent
  wrapped (`{"__value__": [...]}`) as ComfyUI's frontend sends it, since a bare
  list is a link. A row group (Load LoRA's rows) is read as a row count, then each
  row's fields, saved as `<group>.<row>.<field>`. A subgraph output whose link
  the template lost (LTX-2 LoRA's video output) uses the one unconnected inner
  output of its type, if there is exactly one.
- **Results that are only a mask preview** (SAM3 video segmentation) are saved: the
  masks as a black-and-white video at the source's frame rate, or as images.
- **Checking it:** `tools/comfy_coverage.py` (CPU, no weights; see `tools/README.md`)
  converts every installed template RF maps or the Editor lists, validates each
  default graph with ComfyUI one output at a time (link types and required inputs;
  missing local files are counted as skipped), classifies each literal widget
  independently of the option list and fails on a switch or choice input left
  unlisted (checking that it would notice each listed switch going missing), sets
  each listed option (parents left at their defaults
  unless it needs another state; switches also set to their defaults) and checks
  that exactly its input changes, then builds the same values with the page's own
  code (`tools/comfy_payloads.ts`: Create for a plain image or media config with
  badge, reset, untouched and reuse checks, and the Editor's workflow panel) and
  composes them. Installed checkpoints' Automatic templates go through the
  model-backed composer. A graph that builds is not a live run.
- **Previews:** audio plays in a wavesurfer.js waveform player with seek, zoom and
  download (`AudioPreview.tsx`). The 3D viewer (`Model3DPreview.tsx`,
  `model3dScene.ts`) loads glTF/GLB, OBJ, STL and PLY with three.js loaders and
  Gaussian splats (`.spz`, `.splat`, `.ksplat`, `.sog` and a `.ply` with Gaussian
  properties) with Spark; a `.ply` without faces is a point cloud. three.js and
  Spark load only when a 3D result is shown. A GLB over 300,000 triangles or 20 MB is shown as
  a light copy (200,000 triangles, 4K colours): `lightModel.worker.ts` makes it once with
  meshoptimizer beside the page, `/api/v1/media/model-view` keeps it in `cache/3d-views`, and
  the Gallery makes it ahead for the cards on screen. **Full detail** loads the file itself;
  exports and downloads always use it. The view is drawn only when something changes.
- **3D cards:** `core/mesh_poster.py` draws a model's picture on the processor when a job ends or
  a card asks for it (`/api/v1/media/model-poster`), cached in `cache/3d-posters`. The page
  draws only what the server cannot read (splats, compressed files).
- **Image Editor workflows** (`GET /api/v1/editor/workflows`) give each workflow's
  `prompt`, `negative` and `mask`: the Editor shows the prompt boxes and mask tools
  only for workflows that read them (an upscaler that puts the source's
  transparency back is not masked). Extra images take a drop and can be removed.
  The Editor opens images only; Latest generated is the newest image.
- **Editor:** opening a video, audio clip or 3D model (Gallery, Create, Upload)
  shows the media editor (`MediaEditor.tsx`). `GET /api/v1/editor/media-workflows
?kind=video|audio|3d` lists every template that loads one file of that kind
  (`comfy_templates.edit_inputs`: `LoadVideo`, `LoadAudio`, `Load3D`,
  `Load3DAdvanced`), with its description, whether it takes a prompt or an extra
  image, its missing files and options. A run is a generation job with
  `comfy_as_is` and the source (`media_video`, `media_audio` or `media_model`): the
  workflow runs as shipped with its own models (missing files download first), and
  the result can be edited again.
- **Gallery:** videos and audio carry their length; 3D models show their format.
  All four kinds play or render in the details panel and the slideshow, filter by
  kind, and open in the Editor.
- **Models → Download → Recommended:** ComfyUI's Video, Audio and 3D templates are listed and
  downloaded like image templates; **Use in Create** opens their Create mode.
- **A video between two pictures:** `media_image` is its first picture and
  `media_end_image` its last. Both together run the model's workflow for two pictures
  (Wan 2.2 `flf2v`, MiniMax H3 `fl2va`, LTX, VACE); one picture runs as before.
  `frame_loaders` reads from the graph which loader takes which: an input named
  start/first or end/last, a guide at frame 0 or -1, or the first and last place in a
  batch of frames. Reference and key frame workflows are not such a pair. In the model
  settings, `media.end_image` says a model has one and `media.needs_end_image` that it
  runs only with both. An end picture without a start picture, or for a model without
  such a workflow, is refused with a 400. A workflow that would need another model file
  that is not installed, or one made for another version (LTX 2.5 for an LTX 2.3 file),
  does not count.
- **API:** `POST /api/v1/generation/jobs` takes `video_length`, `video_frame_rate`,
  `audio_duration`, `media_image`, `media_end_image`, `media_video`, `media_audio`,
  `media_model` and `comfy_as_is`; each result has a `kind`. `origin` (`create` or `editor`) says
  which page started a job; API clients leave it out and their jobs are recorded
  as `api`. Create shows, blocks Generate on and stops only its own jobs, per
  workspace and audio engine. Uploads stream to disk: 64 MiB for images
  and documents, 2 GiB for video, audio and 3D files. A job that sets `steps`,
  `cfg`, `sampler_name` or `scheduler` without `performance` runs as Own settings;
  the values it leaves out come from the model's workflow.

### VRAM

Its estimate adds working memory for a video's frames
(`model_tasks.working_bytes`: ~0.55 GB per megapixel of each latent frame, four
video frames per latent frame), so long or large clips show "uses system RAM".

A node that runs frames in batches besides the latent (SDPose's keypoint
extractor) gets at most `NODE_BATCH_LIMIT` (4) frames per pass unless its
`batch_size` option is set: ComfyUI reserves memory for the model's latent but not
for such a node's per-frame features, and SDPose's 16 frames at 768×1024 spilled
2–3 GB into system RAM on a 24 GB card (82 s; with 4 frames 34 s and no spill).

Video workflows run as shipped (the Editor's) get the same treatment as Create's
video templates: their `VAEDecode`/`VAEEncode` run tiled and the diffusion model
is freed before each decode. On Windows ROCm, the runner also caps SeedVR2 video
decode tiles at 192 pixels and routes VOID's two internal conditioning encodes
through ComfyUI's tiled encoder. SeedVR2 still manages its own temporal cache.
See [AMD codec tests](integrations/amd-runtime.md#video-vae-workspaces).

### Audio and 3D outputs

- Audio (`SaveAudio*`, ACE-Step, Stable Audio) and 3D (`SaveGLB`, Hunyuan3D, MoGe,
  TripoSplat) workflows run in **Create** alongside image and video templates
  (`RUNNABLE_KINDS` in `comfy_templates.py`).
- Audio templates bind `duration` (`audio_duration`) to `seconds` / `duration` inputs
  (`EmptyLatentAudio`, `EmptyAceStep1.5LatentAudio`, `TextEncodeAceStepAudio1.5`).
- Image-to-3D templates accept an input image (`LoadImage`); TripoSplat saves a
  Gaussian splat (`.spz`) and a turntable video.
- The Library indexes `VIDEO_SUFFIXES`, `AUDIO_SUFFIXES`, and `MODEL_3D_SUFFIXES`
  together (`core/media_files.py`), reading audio duration via PyAV (`audio_info`) and
  3D file sizes (`mesh_info`), and storing `<file>.json` sidecars for Reuse setup.

### Media inputs (`LoadImage`, `LoadVideo`, `LoadAudio`, `Load3D`)

- Templates taking a single `LoadImage`, `LoadVideo` (`file`), and/or `LoadAudio`
  (`audio`) input are selected automatically when Create attaches an image, video, or
  audio file (`media_loader_specs`, `media_template_for`, `from_image`, `from_video`,
  `from_audio`), covering video-to-video, lip sync, frame interpolation, and music editing.
- `media_settings` lists the input media every runnable template of a model loads
  (`needs`) and all it can take (`accepts`). Bootstrap and the model config carry both:
  the workspace marks those inputs Required or optional, the model list names what a
  model needs, and a workspace with no chosen model opens on one that works from a
  prompt. The prompt box follows the template's own prompt input, so a model that
  needs a control video still takes a prompt.
- A promoted integer box that feeds every sampler's seed (SenseNova adds each pass's
  index to it) is RF's seed. Promoted values behind a switch are labelled with the
  switch state they apply to, such as "Steps (Turbo mode on)".
- Staged input files are copied into ComfyUI's input directory for the run (3D models
  into its `3d` folder, which `Load3D` lists) and removed afterwards; their paths are
  stored in `<file>.json` sidecars for Reuse setup. A workflow run as shipped
  (`compose_as_is`, the Editor's media workflows) binds the same staged files to its
  `LoadVideo`, `LoadAudio`, `Load3D` and `Load3DAdvanced` nodes and records the
  workflow as the result's model.
