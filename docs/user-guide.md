# User guide

RuinedFooocus runs as a native **Tauri** desktop application (or over HTTP/WebSocket via `--listen`) backed by a local FastAPI + ComfyUI + audio.cpp server. The left navigation rail groups creative **Workspaces** (**Images**, **Video**, **3D**, **Audio**) alongside **Library & Tools** (**Gallery**, **Models**, **Chat**, **Settings**). On medium viewports (`~820 px`) the sidebar collapses cleanly to a compact icon rail; on very narrow windows navigation wraps above the workspace.

Under each video, audio and 3D model, tags say what it works from: **Text prompt**, **Needs an image / a video / audio** (required, also shown in the model list) and **Optional image / video / audio**.

Each workspace pairs a **Generate** tab with its dedicated processing/editing tab:

- **Images**: **Generate** starts new images or conditioned runs (`Model`, `Size`, `Upscale`, `Hires fix`, `Styles`, `Sampling`, `LoRAs`, `Conditioning`, `Prompt tools`, `Details`), while **Edit & Inpaint** opens the interactive mask/painting/upscale/utility Editor (`EditorPage`).
- **Video**: **Generate** configures ComfyUI video models (frames/FPS sliders with duration readout, start image, input video/audio dropzones, spatial size, sampling), while **Process & Edit** opens multi-workflow video tools (`Depth Anything 3`, interpolation, inpainting, outpainting, pose, character replacement, ASR).
- **3D**: **Generate** configures 3D generators such as TripoSplat (surfacing a centered input dropzone with inline validation when an image is required), while **Process & Texture** handles 3D mesh texturing workflows (`UltraTex`) with interactive 3D viewport previews.
- **Audio**: A top engine switcher cleanly separates **ComfyUI Audio** (ACE-Step music/SFX creation and editing/cover workflows) from **Audio.cpp** (Kokoro 82M TTS, Fish Audio Drama 3, music/SFX, cloning with reference-voice upload, separation stems, and ASR speech recognition).

Draft prompts, model picks, media inputs, and settings are kept independently for **Images**, **Video**, **3D**, **ComfyUI Audio**, and **Audio.cpp** so switching workspaces or Audio engines never overwrites another workspace's work. The center stage keeps live previews above the **Prompt** dock and **Generate** button (showing inline validation reasons whenever required inputs are missing). Gallery **Reuse setup** and **Edit** buttons automatically route assets and generation settings to the matching workspace and engine. Reuse setup replaces the workspace's workflow and model settings with the result's own, so settings you changed since then do not carry over into a result made on defaults.

## What is stored, and where

Online mode is for downloading models, previews, runtimes and updates. Prompts,
images and chats are never sent anywhere: generation and chat run on this
machine, model lookups send only file hashes, model ids and search words for
model names, the popular-model lists send only the chosen category and
sort order, and telemetry of the underlying libraries is switched off at start.

While something downloads, the sidebar shows a downloads button with the file's
name (or how many files). It opens a list of downloads with their size, speed and
progress, where each can be paused, resumed or stopped. Pause keeps what has
arrived; a plain-HTTP download continues from there, while a Hugging Face Xet
download starts that file again. Stop deletes the partial file. **Clear finished**
removes completed, failed and stopped entries from the list.

Everything you type or produce is disposable and lives in two folders of the
data folder:

- `outputs` holds the generated images. Each image carries its prompt and
  settings in its own metadata; that is the only lasting copy of a prompt.
  Images made through the guest interface are kept apart in `outputs/guests`.
- `cache` holds everything else from a session: uploads and files shown in the
  interface, Editor sessions and their images, the Gallery index and
  thumbnails, cached Chat sources and the local Chat server's log. Deleting the
  folder removes all of it; the application recreates what it needs.

Chat conversations are kept in memory only and end with the session. `settings`
holds configuration and never prompt or chat text: **Save current defaults**
saves the model, size, sampling, styles and similar choices, not the prompt or
negative prompt, and clears prompt text an earlier version stored there. The
browser keeps the interface language, text size, theme and the page you were
on. Your workspace drafts (prompts and settings per workspace, the audio engine,
Generate or Process, the Editor's sources) and the Gallery's search, filters,
page and selection last for the open window: they
survive a reload and end when the window closes. Recent results come back from
the backend after a reload. Files you create deliberately stay where you put
them: assistants, wildcard lists and saved PNG settings.

The right inspector of **Images → Generate** has four tabs. **Main** holds core creation settings: image model, workflow selector and options, size/aspect ratio, image number and seed, **Sampling**, **Upscale**, collapsible **Hires fix**, **Qwen Layered** (for layered models), **Styles** (cards/compact/search/bake), collapsible **Sampling & model guidance** (CFG normalization/guidance, sampling shift, PAG, FreeU, Differential Diffusion, Tiled VAE), collapsible **Output format & defaults** (PNG/WebP/AVIF CRF + **Save current defaults**), and **Saved settings (PNG)** (with click or PNG drag-and-drop). **Models** switches between **Cards** and **Compact** views across checkpoints, LoRAs (with **Current model family only** filter), and embeddings (with Automatic/Positive/Negative target control), alongside **Scheduled LoRA** hooks, **SDXL Refiner & Hypernetwork**, checkpoint components (showing **Download missing** only when downloadable files are missing), and local SDXL YAML recipes. **Conditioning** groups reference images, Img2Img & ControlNet (`ControlOptions`), Reference adapters, and **GLIGEN Grounded Layout**. **Prompt tools** holds One Button Prompt, Evolve/Variations, Qwen Rewrite, chat model rewrite, Image-to-Prompt captioning, and collapsible grouped **Wildcards**. Collapsible sections show active override count badges and one-click section resets.

**Reuse settings from Civitai, Forge or A1111:** copy the generation data and paste it into the prompt box. **Use these settings** then sets the prompt, negative prompt, size, seed, model and sampling. If that model is not installed, the current one stays with its own steps and sampler.

**Make a large picture:** turn on **Hires fix** with the seed of a picture you like. It draws the same picture, enlarges it and refines it. Above about 3 megapixels the refining works in overlapping tiles, so 4096×3072 stays clean and needs no more memory than a smaller one. When the workflow's speed LoRA is installed (Anima has one), the refining uses it with 4 steps: about 1½ minutes in total on an RX 7900 XTX. Use an upscaler made for the kind of picture and a denoise of about 0.3.

**Refine faces** (in the Hires fix section, also without Hires fix) finds every face, draws it again on its own and blends it back: eyes and lines get sharper, also for small faces in a group. It works for drawings and photos. The face finder (11.5 MB) is downloaded the first time.

**A 3D character from one picture with all sides:** let an image model draw the same person four times in a row (front, side in profile, back, other side) on a plain background, at 1792×896 or larger. The style **Character from all sides** writes that part of the prompt for you (Krea 2 and Ideogram draw it best). Hires fix with **Refine faces** keeps the small faces sharp. Give that picture to the **Pixal3D** or **Hunyuan3D multi-view** workflow in **3D**: RF finds the figures, tells front, side and back apart, mirrors a missing side and hands them over. It says so when a side is missing. Crop areas you set yourself are kept. Arms held away from the body (an A-pose or T-pose) give the cleanest shape.

**3D quality** (Pixal3D and similar workflows): **High** and **Best** keep fine details such as hair, eyes and buckles, with 2 or 3 million triangles and an 8K texture. They take 6 to 7 minutes on a 24 GB card and make files of about 150 MB; cards under 15 GB get a smaller shape grid. **Standard** is the workflow as published. Values you set yourself under it are kept.

**See what RF is doing:** the progress box at the bottom of the sidebar opens the **Queue**: every running and waiting job with its model, step, live preview and Stop, also jobs from the Editor, Chat or another program.

**Save a size:** type a width and height, name it and click **Save size**. It is listed for that model family until you select it and remove it.

**Images → Edit & Inpaint** edits an existing image via Gallery picker, Latest generated, or upload without triggering empty-state errors. Filter the action list with category pills (**All**, **AI Edit**, **Mask & Cutout**, **Restore & Upscale**, **Adjust & Compose**), pick an **Image action** (and image-only **Image model**) in the right sidebar, adjust parameters, and click **Run** (or draw masks/paint directly on the canvas). In **Video → Process & Edit**, **3D → Process & Texture**, and **Audio → Process & Clone**, the source bar provides **Choose from Gallery**, **Latest generated**, and **Upload**, and ASR runs display copyable **Recognized text** below the stage.
**Guided workflow** walks through a fixed sequence one step at a time. **New background, then refine and upscale** cuts the subject out, takes a background from an image file or a prompt, places the subject on it, refines the result with a prompt and upscales it; **Refine and upscale** does the last two steps. Every step is an ordinary history step: Undo steps back through them, and **End workflow** keeps the image as it is.
When the working area is narrow or text is enlarged, the stage, prompt dock, and inspector stack cleanly and scroll without clipping.
Settings groups appearance/language, profiles/storage, hardware/backends, image runtime, Local Chat, generation defaults, connections and maintenance. Text size, language and theme can apply immediately in the browser; Save keeps the theme for later launches. Startup preferences need a restart. See [Settings](settings.md).
Optional hints open with the **?** beside a control. Click, tap or focus it and
press Enter to show the hint; activate it again to close. Hints stay in the page
flow so their links remain usable without covering another control.

## Image models

- **Models → Installed** browses local checkpoints, LoRAs, and embeddings in **Cards** or **Compact** layout; **Models → Download** opens the shared catalogue (showing source tabs when multiple download sources exist, **By task** cards with visual thumbnails or inline **Play sample** audio previews, and **audio.cpp** packages with download size and estimated VRAM vs GPU memory).
  Card previews are small stills of the publisher's pictures. A model shown only by
  videos or animations gets a frame of one (Civitai renders it; a Hugging Face clip
  is decoded locally). Filter by category, workflow or quantization; select a card for its cached preview,
  source/license, companion status and resource information. Downloads have progress
  and cancellation and do not activate a model.
  A download brings what the model needs to run, each with its own line in
  **Downloads**: a Recommended card fetches every file its ComfyUI workflow lists;
  an image, video or audio model from Civitai, Hugging Face or a URL queues the parts
  its workflow loads (text encoder, VAE...) as soon as the model file is in; a vision
  chat model brings its projector; an audio.cpp model brings its parts. Parts already
  installed are skipped, and a part already downloading is not fetched twice. Use an installed checkpoint explicitly
  in Images, or keep selecting local models there. **Browse model catalogue** in Images
  opens this same view. See [model folders and acquisition](model-folders.md).
- A model is supported when ComfyUI recognises its file and ships an official image workflow
  template for that kind of model, for example SDXL (including Pony, Illustrious and NoobAI),
  Anima (the default), Qwen Image and Qwen Image 2.1, Qwen Image Edit and Layered, Flux 2, Krea 2,
  Z-Image, Lumina 2, Chroma, HiDream, Ideogram 4.6 and MOSS Image. New ComfyUI templates add models
  without an RF update. SD 1.5 and SD 2.x, and families without a ComfyUI template, are not offered.
  See [ComfyUI-native design](comfyui-native-design.md).
- **Models → By task** lists every task ComfyUI's templates cover (text to image, image edit,
  inpaint, ControlNet, upscaling, background removal, depth and more). Each task shows the models
  that can do it with their download size; pick one to download it or open it.
- **Model options** in each workspace lists the selected model's own options from its official
  ComfyUI template (for example magic prompt, turbo mode, prompt enhancement). They
  apply when Generate runs the template. Its **Workflow** list picks any official
  ComfyUI template for the model (for example relight or depth control); images come
  from Image tools. Automatic picks one from the request and names it ("Automatic ·
  Text to image"); only that workflow's options show and are sent, and options you
  set for another of the model's workflows come back when your inputs change back.
  A workflow that reads input images says which are missing and takes you to them.
- Some workflow options have their own editors. The settings panel shows a small
  picture with **Edit crops**, **Edit layout** or **Edit curves**, which opens a large
  editor: crops share one canvas (on the source image when it is known), layout
  boxes can be drawn, moved, resized and described, and each tone curve gets a large
  graph with typed points. **Done** keeps the changes, **Cancel** or Esc drops them.
  Colour palettes are edited in place, with exact hex values. On a short window the
  editor shows the canvas and the properties one at a time. Crop and layout canvases
  zoom from 100 to 600 % (the zoom buttons, or Ctrl + wheel at the cursor); **Fit**
  shows the whole canvas again.
- Crops are checked against the actual source image. When a template's crops were
  set for a larger sheet, the editor says so and offers **Fit regions to the
  source**, which scales every region onto your image (stretched, and said so, when
  the shapes differ). Regions outside the image are marked **Outside**, and
  **Done** stays disabled until every crop fits.
- While Automatic works out which workflow to run, its settings wait; if it cannot,
  the message under **Workflow** offers **Retry**, and Generate waits until it can.
  When no workflow fits your inputs, Automatic says why (for example, that the
  workflow starts from an image) and offers **Add a source image** when that is the
  reason; Generate is blocked until the inputs change or you pick a workflow. **Edit & Inpaint** also lists ComfyUI's basic image workflows that need
  no model, such as colour adjustment.
- Generate always uses what the page shows: it waits for a sampling change you just
  made and for the selected workflow's settings to load. If they fail to load, the
  message beside Generate offers **Retry**.
- Generate and the Editor show only the controls the selected model uses. Models that
  sample without CFG (Ideogram 4.6, Flux 2) hide the negative prompt, CFG, Clip skip,
  CFG normalization, guidance modes and PAG; LCM noise appears only with the `lcm`
  sampler; VAE decoding is hidden for pixel-space models; the SDXL refiner export
  shows only for SDXL. **Model options**, right after Sampling, lists what the
  model's ComfyUI templates offer (for Ideogram 4.6 the magic prompt, and under
  **Advanced** its Snapback settings); see [Ideogram 4.6](integrations/ideogram46.md).
- Safetensors and GGUF checkpoints, including UNet-only files. **Models → Installed → Model → Image model components** lists
  and downloads the text encoders and VAE a checkpoint needs. The compact status view separates local/published sizes and reports unique required missing bytes; embedded components add no download. Paths and URLs are under **Component locations and sources**. Unknown/custom sizes keep totals unresolved; refresh does not download.
  ComfyUI detects checkpoint configuration directly. Each workflow uses its own text encoder and VAE
  when you have them; a component you chose, or one built into the checkpoint, takes their place.
- Checkpoint tools (size and tensor types, a damage check, FP16/BF16/INT8/FP8 conversion) live in the
  **Models → Installed** checkpoint drawer (and under `/api/v1/models/checkpoints/{name}/inspect`,
  `.../quantize-plan`, `.../convert`). Existing destination files are never overwritten.
- If a checkpoint cannot load, the error names the cause: a missing file, a missing text encoder or VAE, a
  damaged or incomplete download, or a file that is not an image checkpoint.
- Drop a finished model file into `models/inbox` while RuinedFooocus is running.
  The sorter checks it in the background and moves it to the configured model
  folder once it can identify its category. See [Inbox sorting](model-folders.md#inbox-sorting).
- Custom model and output folders in `settings/paths.json` (on Windows use `/` or `\\` instead of `\`).

## Prompts and styles

- **Images → Main → Styles** groups visual styles by category. Select several to apply them in
  order when generating, or add `<style:name>` directly. Search keeps selections in other groups.
  Preview shows style text without running enhancement; Bake into prompt applies it once and clears
  those selections, with Undo that protects later edits. Optional prompt processors are in **Prompt tools**.
  Styles come from `settings/styles.csv` and the bundled catalog.
  Category headings are never styles. Custom rows override bundled styles by name; loading styles
  does not rewrite your file, and empty templates keep your prompt intact.
- Wildcards: type `__name__` to insert a random line from your `wildcards/name.txt`. For a bundled example, use `__words__` from the [packaged word list](../ruinedfooocus/resources/wildcards/words.txt). Official choices ship in `ruinedfooocus/resources/wildcards/`; custom files take precedence.
- Change words while the picture is made: `[cat:dog:0.5]` paints a cat for the first half of the steps and a dog after it, `[snow:0.3]` adds snow after 30%, `[fog::0.7]` drops fog after 70%. A number of 1 or more counts steps. It works in the negative prompt too; Ideogram's magic prompt rewrites the whole text and uses the final words.
- **Prompt variations** preserves the original and an indexed parent, with 1–9 reviewed candidates. Preview does not generate or change image count. Apply/Undo protect later edits. **Generate reviewed candidates** explicitly queues one image per candidate and disables automatic typed-prompt replacement. Words and One Button work without image weights. Tokens is opt-in and requires the selected model's compatible tokenizer already cached in RAM; unloaded, changed and multi-encoder tokenizers are unsupported. It protects quoted text, numbers and prompt syntax, but arbitrary token changes can still produce poor wording.
  Preview/Apply/Undo check the current browser draft again when a response arrives.
  Typing while a result is returning keeps your newer text. A delayed Random Prompt
  or One Button suggestion remains available as a pending result; applying it is an
  explicit replacement or append action. Undo refuses to replace a newer manual edit,
  including an edit that restores the same visible text.
- LoRAs from **Models → Installed → LoRAs & embeddings** or with `<lora:name>` / `<lora:name:0.8>` in the prompt. The name is the
  file name without folder or extension, in any case, or any part of it that matches only one installed LoRA
  (`<lora:realismenhancer>`); an ambiguous name lists the matching LoRAs. A LoRA selected as a card and typed in the
  prompt is applied once, with the prompt's weight. Each chosen LoRA
  (**Models → LoRAs**) shows its trigger words, a character's looks (the tags the maker's own pictures share)
  and the outfits and notes from its Civitai page. Click words to add them to your prompt, click again to remove
  them. **Add trigger words and character looks when generating** does it for you, so the character stays the
  same in any scene. Your own words win: "red dress" keeps the usual clothes out, "blonde hair" the usual hair.
  A new LoRA starts at the maker's strength when the page names one. **Turbo mode** works together with your own
  LoRAs.
- **Prompt tools → One Button Prompt → New random prompt for every image** lets One Button write each image's
  prompt instead of the typed one. **One Button Prompt options → Save preset** keeps your options as a preset.
- Put `---` on its own line to queue several prompts. Automatic negative prompt is available.
- **Power-ups → Scheduled LoRA** adds up to eight local LoRA or checkpoint sources
  with **Keyframes** (manual step starts `0–1` and strengths), **Interpolated** (`Linear`,
  `Ease in`, `Ease out`, `Ease in / out`, start/end steps, start/end strengths, and
  keyframe count), or **Strength list** schedules. It starts **Off** and applies after
  the selected/prompt LoRAs; Model and CLIP strengths are separate, and **Schedule
  CLIP** is optional for models with an external CLIP target. Replaying a saved setup
  restores its full Scheduled LoRA configuration.
- **Prompt tools** has [One Button Prompt](https://github.com/AIrjen/OneButtonPrompt) for random prompts. Its
  **Generate prompt** action puts text in your draft; the main **Generate** starts the image separately.
  Choose a preset and optionally enter a subject. Custom options and optional enhancement stay collapsed.
  Prompt format follows the checkpoint: tags for SD/SDXL, anime tags for Illustrious/NoobAI/Pony, tags with a
  description for Anima, and natural language for Flux, Qwen and similar models.
  The bundled **Weird Hats** preset keeps existing saved selections and custom edits under its old spelling.
  If both spellings already contain custom presets, each saved selection keeps its own values.
- Old saved style selections stay inactive until explicitly selected or saved with **Save current defaults**.
  PNG metadata records the original prompt and applied styles alongside the final rendered prompt, so
  replay does not apply styles twice.
- **Prompt tools → Rewrite with chat model → Preview rewrite** and prompt enhancement use the selected local chat model. Rewrite instructions are bundled
  under `ruinedfooocus/resources/prompt_presets`; add your own in `prompt_presets`. Legacy `llamas` entries still work.

## Embeddings

Open **Models → Installed → LoRAs & embeddings** for one preview-card list. Search by publisher name or filename; the optional All/LoRA/Embedding filter only narrows the list. LoRAs and embeddings can be active together.

Double-click a card or drag it into the selected area to activate it. Select a LoRA card to change its weight or remove it. Each embedding under **Images → Models → Embeddings** has its own target selector (**Automatic**, **Positive**, **Negative**): **Automatic** recognizes negative embeddings such as `lazyneg`, `lazyhand`, `EasyNegative` and `badhandv4`; other embeddings default to Positive. Choose a different target and press **Activate** to move an unchanged reference inserted by this session. Other resources and prompt text remain intact. Manually typed, edited or replayed references stay under your control; edit those directly in the prompt.

You can also type an installed embedding's name, for example `lazypos, 1girl` and `lazyneg, lazyhand` in the negative prompt. Readable triggers go at the start of the chosen prompt. The native CLIP encoding path resolves installed, unambiguous triggers to ComfyUI references internally; explicit `embedding:name` syntax remains supported. Selected cards show active LoRA weights and Positive/Negative references. **Remove** undoes only an unchanged insertion owned by this session.

Publisher artwork and names come from local sidecars or the metadata cache. Exact `<filename.ext>.preview.png` sidecars take priority. Missing artwork uses a local category image labelled **Default preview**, including image-model and download cards. Failed or rate-limited publisher requests retain usable cached artwork; Refresh respects the publisher cooldown. Full filenames remain in resource details and searchable; internal identities distinguish resources without displaying technical IDs or long filenames. Metadata lookup runs in the existing background model scan and respects offline/local-metadata preferences.

Canonical embedding files belong in `models/embeddings`. Legacy folders remain readable when configured, but new installations do not create duplicate alias directories. Configure **Settings → Profiles & Storage → Paths → Embedding Folders**, save and restart for custom roots.

For the author's Lazy examples with compatible Illustrious/Noob/SDXL models, add `lazypos` to the positive prompt and `lazyneg` to the negative prompt (`embedding:lazypos` works the same). Pony examples use `lazyup`/`lazydn`; select only installed resources. These are prompt references, not substitutes for model compatibility or a guarantee of image quality.

Textual inversion requires a compatible text encoder and matching embedding dimensions. SDXL
tokenizers support matching embeddings; availability in the browser does not certify compatibility
with every checkpoint or text encoder. Adding a reference edits prompt text only; Generate remains a separate action.

## Image tools

The full tool panels are in **Power-ups**. The main **Image action** selector
handles the common editing steps; the same source, mask and generation controls serve both.

### ComfyUI workflows in the Editor

**Image action → ComfyUI workflow** runs any official ComfyUI workflow on the current image:

- **Model workflows** come from the selected image model (edit, style reference, inpaint,
  ControlNet, relight, layers and more). A workflow built on the model's base checkpoint runs
  your selected checkpoint, fine-tunes included; a workflow built on a dedicated model (for
  example Qwen Image Edit) runs that model and names it in the panel.
- **Tool workflows** (upscale, background removal, depth, segmentation...) run as ComfyUI ships them.
- A workflow that is not fully installed says it **downloads its files on the first run**,
  model and tool workflows alike; workflows built only from ComfyUI nodes need no download.
- A workflow with a prompt enhancer receives your text as its user prompt; the enhancer's
  own instructions stay as ComfyUI ships them.
- Inpainting workflows switch the canvas to mask painting: paint the area to change. Only the
  painted area changes, and the result keeps the source image's size. A workflow that redraws
  the whole picture (Anima's inpaint) is colour-matched to the source before the painted area
  is blended in, so it does not show as a paler box. The prompt, negative
  prompt and mask tools appear only for workflows that use them (an upscaler has none).
- Workflows that take several images show a slot for each extra image; choose or drop them
  before Run, and remove one with its ✕.
- Each workflow's own options (turbo mode, strengths, steps...) appear under it, with
  rarely used ones under **Advanced**, grouped by the part of the workflow they belong to.
  Settings that only apply with a switch in one state (Turbo mode off, prompt enhancer on)
  appear only in that state.

### Videos, audio and 3D models in the Editor

Open a video, audio clip or 3D model from **Gallery**, a workspace's **Editor** or
**Upload**, and the Editor shows it with every installed ComfyUI workflow that takes
that kind of file: for videos upscale, frame interpolation, depth and pose maps,
inpainting, editing and video-to-video; for audio ACE Step editing and music cover;
for 3D models texturing. Pick a workflow, describe the change if it takes a prompt,
add the extra image it asks for, set its options and **Run**. The workflow runs as
ComfyUI ships it with its own models, downloading missing files on the first run.
**Edit this result** continues from the result. Uploads accept videos, audio and 3D
files up to 2 GiB.

The 3D viewer shows models **As painted** by default: the texture exactly as made, without
the viewer's lights, as ComfyUI renders it. Pictures made into 3D already carry their
shading, so lighting them again turns small bumps, such as a face, into dark blotches.
**Lit** (the same button) lights the file's own materials instead, which suits models with
clean shapes and their own PBR maps. The choice is remembered.

### Mesh tools: optimize, unwrap, render, inspect, STEP/3MF

In **3D → Process & Texture**, open a result and pick a mesh tool from the workflow
list. The first three run as jobs on ComfyUI's own mesh nodes, on the GPU:

- **Optimize (decimate and bake)**: a lighter, clean mesh that keeps the model's
  look. It welds the mesh, fills small holes, keeps the chosen share of triangles
  (25% by default), lays out new UVs, and bakes the original onto them: its colours,
  metal and roughness (when it has them), its surface detail as a normal map and its
  creases as ambient occlusion. **Texture resolution** sets the size of the colour
  and normal maps (1024, 2048 or 4096); metal, roughness and ambient occlusion are
  baked at up to 1024, as they carry little fine detail. On an RX 7900 XTX a
  142,000-triangle model takes about 1½ minutes, a 700,000-triangle one about 2. **Rebuild as one closed surface** first rebuilds a broken mesh
  (holes, overlapping or inside-out parts) as one watertight solid, as 3D printing
  needs; thin parts may thicken. The GPU path has no triangle limit.
- **Unwrap UVs**: a new UV layout with the model's look baked onto it, to paint or
  texture it again.
- **Render studio preview** produces a single view or four views (front, right,
  back, left) up to 4096 pixels. Choose **Texture** to see colours, **Clay** to
  inspect shape, **Surface normals** to check orientation or **Depth map** to see
  how far surfaces sit from the camera. ComfyUI renders views up to 512 pixels
  at twice their final width and height to reduce jagged edges.

The workflow list follows the source format. GLB, OBJ and STL support all five
mesh tools. Self-contained glTF also supports unwrap and render. Gaussian
splats can be viewed but have no triangle mesh to optimize.

Turn off **Keep the look** for shape only. Without a GPU these jobs run on ComfyUI
on the processor (baking then takes minutes); shape-only jobs and clay renders use
Sculta there when compatible. Rebuilding a surface, baking textures and renders
above 2048 pixels require ComfyUI even when the GPU runs out of memory.

[Sculta](https://github.com/wrong-nebula/sculta) (GPL-3.0-or-later), a small CPU mesh
engine, also provides:

- **Inspect · Sculta**: triangles, vertices, size, volume, surface area, separate
  pieces, open and non-manifold edges, and whether the mesh is a watertight solid.
- **Redraw the face**: sharpens a character's eyes and mouth. An image model you choose redraws
  the head from the front, and the result is painted onto the texture; the shape and the other
  maps stay. Describe the face and style in the prompt ("anime girl, violet eyes"). 0.35 only
  sharpens, 0.5 also mends broken eyes. The character must look forward; GLB files only.
- **Export as STEP or 3MF · Sculta**: STEP for CAD programs, 3MF for 3D-printing
  slicers, or STL, OBJ and GLB, in millimetres, centimetres, metres or inches.
  **Longest side** scales the model to that length (100 mm by default; 0 keeps the
  generated size, about 2 m for most models). Imported meshes become faceted STEP
  solids, which CAD programs open but cannot edit as features. Sculta opens GLB, OBJ
  and STL files up to 32 MB and 200,000 triangles: optimize larger models first.

Results are saved in the outputs folder with their settings and appear in the
Gallery's **3D** tab (renders under **Images**). 3MF files open in the viewer; STEP
files show a picture of the mesh and a download button.

Install or update Sculta in **Settings → Hardware & Runtime → Sculta mesh tools**,
or when a Sculta tool asks. RF downloads the CLI for your OS (about 5 MB) from
Sculta's latest GitHub release into `repositories/sculta`, and checks it against both
the release's SHA-256 digest and its checksum file before unpacking. Sculta reads
only a private copy of the mesh.

### Audio with audio.cpp

**Models → Audio → Download → audio.cpp** looks like the other download pages. A
line at the top shows the installed audio.cpp version, its build and your GPU's
memory, with **Install audio.cpp**, **Update audio.cpp** or **Reinstall**.

Below it, chips filter by kind (Text to speech, Music and sound, Talking video,
Voice conversion, Audio tools, Speech recognition, Speech analysis), a menu picks
the support level, and **Installed** shows only models you have. Each model is a
card with its kind, where it runs here (ROCm or CUDA, Vulkan, CPU), the version
its button downloads, that version's download size and estimated VRAM (orange
when it is more than the GPU has), and **Download**. A running download shows a
progress bar with bytes, percent and Cancel, and keeps going if you leave the
page. Cards are sorted by where they run, fastest first: ROCm or CUDA, then
Vulkan, then CPU.

Clicking a card opens its details: what it does and where in RF (for example
"Voice Cloning · Editor"), its support note, its languages, a **Model** menu when
the family has several models, and every **Version** with its size and VRAM. The
largest version that fits your GPU is marked **Best for your GPU**, and a line
says what its precision costs in quality. Download fetches the chosen version and
the parts it needs (listed under "Includes"); the bin button removes it. **Retry**
restarts a failed or cancelled download. A version whose files Hugging Face does
not have says "Not on Hugging Face".

The support menu has three levels:

- **Supported:** verified on this kind of GPU; every function the app offers
  works. A note says how to use one where it has a set form (a language code, a
  word list for voice design).
- **Experimental:** runs, with its limit stated in the details (for example a
  model that runs on the CPU, or one that needs score files audio.cpp does not
  make). Its card has a warning mark.
- **Not supported:** cannot run on this computer, each with the reason: an
  operation audio.cpp's backend lacks, a model larger than the GPU's memory, or a
  bug in audio.cpp's build for this system. These offer no download.

The tag "audio.cpp: Experimental" is audio.cpp's own rating of the model; the
support level is RF's verification.

On AMD GPUs, RF runs audio.cpp's Vulkan build, which is faster for most models.
AuK, Ditto, SoulX FlashHead, LiveAvatar and SheetSage2 need operations that build
lacks, so RF runs them on audio.cpp's ROCm build instead. RF downloads that build
next to the Vulkan one the first time you use one of these models, and marks their
cards ROCm. The record behind the tabs is
`ruinedfooocus/resources/audiocpp-verification.json`.

While online, starting an audio.cpp job downloads any missing files from its
selected package or selected dependency before generation. It reuses files
already installed. In Offline mode, install those files before running the job.

- **Audio → Audio.cpp:** text to speech, voice design, music and sound
  effects. Type the text, set the model's options and Generate. Speech models that
  support it **Play while generating** (on by default): you hear the speech as it
  is made, Stop ends it at once, and the full clip is saved when it finishes.
- **Audio → Process & Clone → Audio.cpp:** with a clip open, clone its voice,
  edit, separate stems, convert or enhance it, transcribe it (also a video's
  sound), align a transcript, find speakers, voice activity, labels, wake words,
  turns or MIDI. Text results show in the panel with timestamps. **Talking
  Video** models (LatentSync, LiveAvatar, FlashHead, TalkingHead, Ditto) animate a
  portrait image or video from the open speech clip and return an MP4 with that
  audio.
- **Languages:** the model list shows what each model speaks (Irodori:
  Japanese; Kokoro: 9 languages; Fish Drama 3: any language), the full list is
  under the picker, and **Language** is a dropdown of the model's own languages.
- **Several speakers:** dialogue models read speaker-tagged text, and the prompt
  box shows each model's format. **Speaker voices** takes a voice per speaker, in
  the order the text tags them: an uploaded recording, or **a preset voice** (one
  of Kokoro's 54 voices, such as "George · British English, male"; Kokoro 82M must
  be installed, and each preset is recorded once and kept). Add up to the model's
  limit (four; Fish Drama 3 sixteen). Give every speaker a voice: without one,
  VibeVoice may repeat lines and the Fish models speak every line in one voice.
  - VibeVoice: lines like `Speaker 1: …` / `Speaker 2: …`.
  - MOSS-TTSD: `[S1] … [S2] …`.
  - Fish Audio S2 Pro and Fish Drama 3: `<|speaker:0|> … <|speaker:1|> …` (counted
    from 0), with each recording's transcript beside it. Voice Cloning needs no
    separate clip when speaker voices are given.
- **From Chat:** ask for a spoken dialogue ("a woman asks a British man about his
  trip"). Chat picks a dialogue model, writes the text in that model's format and
  chooses a preset voice for each speaker.
- Settings are grouped: **This run** (the common ones up front, the rest under
  Advanced), **Adapter** and **Model settings** (changing these reloads the
  model). Voices and languages show readable names with their code, for example
  "Heart · American English, female (af_heart)" or "Japanese (ja)". Settings the
  model would ignore for the task are not shown (input-audio settings appear only
  where there is input audio).
- Options marked * are required; a value the model does not accept is marked in
  red before you run. Some models have a setting twice: "(model default)" applies
  to every run and reloads the model, "(this run)" overrides it once.
- A model that needs another (Qwen3-ASR's timestamps need a forced aligner and a
  voice activity model) shows a picker of the installed ones and says what needs
  it.
- **Files:** options that read a data file (a speaker embedding `.npy`, an RVC
  `.index`, a voice state) take only the types the model reads. "Export" switches
  save a file the model writes (a voice state, a speaker embedding) next to the
  result; data a model returns (speaker probabilities) is saved the same way.
- **Adapters:** put a family's audio.cpp adapters in
  `models/audio_cpp/loras/<family>/` (Fish Drama 3: one folder per adapter with
  its `adapter.json` and `adapter.safetensors`); pick one and its strength under
  **Adapter** (None runs the base model). Strength and rank limits appear once an
  adapter is chosen. Where the installed audio.cpp supports it, **Switch adapters
  without reloading** keeps the model loaded and changes adapters between runs;
  otherwise a new adapter reloads the model.
- **Timed results:** transcripts, aligned words, speaker turns and voice activity
  are listed as rows with their time range and, for speakers, a speaker label.

Results play in the waveform player and keep their settings for Reuse. MIDI
results are in the Gallery under Audio, with a download.
**Update audio.cpp** installs its newest release and model list.

### Making videos, audio and 3D models

The **Video**, **3D** and **Audio** workspaces in the sidebar each list their
installed models. Each shows only what its ComfyUI workflow uses:
video models take a prompt, size, length, frame rate and an optional start image
(offered in the middle of the empty stage as well as under the settings);
audio models a description, duration, lyrics (ACE Step) and an optional input clip;
3D models an input image and no prompt. Audio plays in a waveform player with seek
and zoom; 3D models (glTF, OBJ, STL, PLY, 3MF and Gaussian splats) open in a viewer you
can orbit and zoom.

While a video generates, the stage shows the first frame as it forms, with the step,
speed and time left beside the percentage; audio and 3D jobs show progress and speed
(their models have no picture to preview). The last step says what it is doing, for
example **Decoding and saving the video...**.

- **Save as...** beside **Save a copy** (on the stage and in the Gallery) converts a
  copy of a video to MP4, MKV, MOV or WebM, and audio, or a video's soundtrack, to WAV,
  MP3, FLAC, Ogg, Opus or M4A; the result itself is not changed. **Extract audio**
  writes a video's soundtrack as WAV (or MP3/FLAC) to hand to Audio → Process; a
  video without sound says so.
- **Export as...** in the 3D viewer writes a GLB result for other 3D tools, textures
  included where the format has them:
  - **GLB** (the file itself) and **glTF + BIN** (ZIP): Blender (File → Import →
    glTF 2.0), Godot, Unreal, Unity with the glTFast package.
  - **OBJ + MTL + textures** (ZIP): Blender, Unity (drag the unzipped folder into
    Assets), Maya, 3ds Max, Cinema 4D. The MTL names the base colour (`map_Kd`),
    normal (`map_Bump`), emissive (`map_Ke`) and the metallic and roughness images
    split from glTF's packed image (`map_Pm`, `map_Pr`; Blender reads them).
  - **STL**: geometry only, Z up, for slicers and CAD.
  - **PLY**: vertex colours, Z up; a textured mesh gets its base-colour image sampled
    into the vertex colours (detail follows the mesh's density).

  FBX, Collada (DAE) and USDZ are not offered: writing them needs the FBX SDK or
  Blender, pycollada and usd-core, which RF does not ship. For FBX, import the GLB in
  Blender and export FBX there. Models compressed with Draco or meshopt are exported
  as GLB only. Gaussian splats have no mesh and keep their own format.
  For CAD (STEP) and 3D printing (3MF), use Sculta's export (see
  [Mesh tools](#mesh-tools-optimize-unwrap-render-inspect-step3mf)).

- **Gallery** has tabs for **All**, **Images**, **Videos**, **3D** and **Music &
  audio**. Double-click a result to see it across the page, with the others in a
  strip below, **Full screen**, and the arrow keys to move between them.
  **Back to the grid** returns to the selected card. Closing the details panel
  also closes the large viewer. A search, filter or page change keeps the
  selection only if the file is still on the displayed page.
  A 3D card shows a picture of the model, which the window renders once
  with its 3D viewer and keeps in the cache.

#### What the 3D models make, and Blender

ComfyUI's 3D templates (Models → 3D) make:

- **Textured meshes** (Pixal3D or TRELLIS.2, one image in): a GLB with UVs and PBR
  textures (base colour, metallic/roughness/occlusion, normal). Blender opens it with
  File → Import → glTF 2.0. A full-body character comes out at about 700,000
  triangles; **Decimate Mesh: target face count** in the template's options lowers
  that. For more detail on a 24 GB card, raise **Remesh Mesh: resolution** from 768
  to 1024 (about 5 minutes instead of 3) and give it a square, front-facing picture
  with a simple silhouette. Leave the voxel detail (**target resolution**) at 1536
  and the structure grid at 32: 2048 with 64 needs more memory than 24 GB and runs
  for hours. Models are not rigged: for animation, rig them in Blender (Rigify) or a
  service such as Mixamo; a front-facing, A- or T-posed input image helps.
- **Untextured meshes** (Hunyuan3D 2.0/2.1, from one image or several views): shape
  only, for sculpting, printing or texturing with **UltraTex** (3D → Process &
  Texture).
- **Gaussian splats** (TripoSplat, Idol): photo-like point clouds for viewing; they
  have no mesh, so Blender needs a splat add-on to show them.
- **Depth to mesh** (MoGe): a mesh of a photo's or panorama's surface.
- **SAM 3D Body**: a human body mesh from a photo.

For a character, first make a full-body, front-facing picture on a plain background
in Images (for example with Anima), then use it as the 3D input.

#### Moving between models, and Free GPU memory

One heavy runtime holds the GPU at a time. RF frees the previous one when a job
needs another:

- Loading the Chat model stops audio.cpp's server; an audio.cpp job unloads the Chat
  model. Any image, video or 3D job stops audio.cpp.
- ComfyUI's loaded models are freed when the next job is a different kind of work:
  image → 3D model → mesh tools → texturing (UltraTex) → another 3D or video
  template. Two jobs of the same work (a batch, or image after image) keep their
  models loaded, so they start at once.
- A mesh tool that runs out of GPU memory frees ComfyUI's models and tries once
  more on the GPU. If it fails again, Sculta runs it on the processor; the job's
  status line and the result's settings (`mesh_tool_note`) say why, and that
  Sculta's result has no texture or vertex colours.

**Free GPU memory** (Settings → Maintenance → **Unload all models**, and **Free GPU
memory and retry** in the 3D viewer) unloads the Chat model, stops audio.cpp and
frees ComfyUI's and helper models. While a job runs, is paused or waits, it is
refused (the job keeps its models); try again when the job ends.

RF also frees its models on its own, never during a job (`app/resource_monitor.py`,
the memory meter in the sidebar shows what it holds):

- **Another program needs the GPU** (a game, for example): free GPU memory is
  low _and_ other programs' use has grown by 1 GiB or more since RF loaded its
  models. A large model that fills the GPU by itself stays loaded: llama.cpp fits
  it to leave about 1-2 GiB free.
- **The system is low on RAM** while RF keeps models in system memory.
- **Idle** for the minutes set in Settings (`unload_idle_minutes`, 15 by default;
  0 turns this off).

- **MIDI** results play in the window with a simple built-in synth, and **Save as WAV**
  renders them to audio. The MIDI file keeps every instrument for a music app.

### Files, results and the keyboard

- **Drop files** onto the field that uses them (a start image, input video or
  audio, a reference, a saved-settings PNG): only that field is filled, and a file
  of the wrong type is refused with a message. An image dropped anywhere else
  opens in the Editor.
- **The result bar** above a result shows its file name and the prompt that made
  it. **Edit** or **Process** opens it in the Editor; **Save a copy** asks where
  to save it in the desktop app and downloads it in a browser; **Show in folder**
  appears in the desktop app when the backend runs on the same PC; **Copy the
  prompt used** copies that prompt (not what is in the box now), and **Use this
  prompt** puts it back in the box. **Expand** shows an image full-window; Esc
  closes it.
- **Generate** says what it still needs beside the button; clicking it takes you
  to that field (opening its tab or section). Media inputs say whether they are
  optional or used only together with another input.
- **Keys:** Ctrl+Enter generates and Esc stops this workspace's job (Esc in a
  text field, an open list or a dialog only closes or leaves it). Arrow keys,
  Home and End move between tabs such as the inspector's.
- **Transcripts** and other timed results in the Editor: click a time range to
  play the source recording from there.
- **Leaving a page keeps your work.** Pages you have opened stay as you left them
  while the window is open: the Editor's image, mask, prompt and options, the
  Gallery's search, filters, page, scroll and selection. An Editor run finishes
  while you are elsewhere; a dot on **Images** shows it is working and a message
  says when the result is ready. Media playing on a page you leave stops.
- **Gallery** settings always belong to the selected file, however fast you move
  between files. A finished job refreshes the page you are looking at instead of
  jumping to the first. A file deleted elsewhere says so and offers to refresh.

### Desktop feature coverage

These capabilities have controls in the desktop UI:
checkpoint tools (**Models → Installed** drawer), PhotoMaker references
(**Images → Conditioning → Reference adapter**), local YAML checkpoint recipes
(**Images → Models → Components**), per-embedding Positive/Negative targets
(**Images → Models → Embeddings**), **Chat model diagnostics**, **Documents and RAG**,
**Refresh chat runtime**, and saved **Reasoning defaults** (**Settings → Hardware & Runtime**),
WeVisOne detection and matting (**Editor → Image action**), and **RGB curves**
(**Editor → Adjust image**).

The workspaces show each model's own guidance options and hides the ones that do nothing for it:

- **Native sampling & guidance:** CFG normalisation (strength, before-CFG, and Lens's recipe
  strength), the Qwen Image 2.1 schedule, MOSS edit format/strength and skip layer guidance,
  HiDream O1 noise scale and seam smoothing. LCM noise options appear while the sampler is `lcm`;
  VAE tile size and overlap appear with **Tiled VAE** (not for pixel-space models).
- **Hires fix:** the seed of the second pass, and the latent upscale method with the Latent upscaler.
  The upscaler list includes upscalers you added yourself (`.safetensors`, read once
  to learn their scale). A Hires image saves its Hires settings and both sizes
  (the file's, and the first pass as `generation_width/height`), so **Reuse** makes
  the same image again.
- **Power-ups → Img2Img / ControlNet:** Canny thresholds for the Canny presets; for the Depth presets,
  whether the image is a photo (estimate depth with Depth Anything 3 small/base or Lotus, at a
  chosen resolution) or already a depth map. **Control recipe → union** picks the Union control type;
  **alimama-inpaint** (Qwen Image, with the **ControlNet / T2I adapter** preset) takes its own source
  image and either a mask (white changes, black keeps) or canvas extension per edge.
- **More options → Output format:** PNG, EXR or AVIF, with bit depth and colour space (EXR HDR and
  linear spaces) and AVIF quality.
- **Upscale:** the factor filter (2× or 4×) lists only upscalers that enlarge by that factor.

Blank number fields mean the model's own value (or Off).

Use **Latest generated** to open a completed image, or **Choose from Gallery** and
select its tile. Before anything is generated in this session, an empty Editor
opens the newest Gallery image; an image that is already open is never replaced.
In **Power-ups → Image tool**, choose **Detect objects** to find objects or
**Segment (SAM)** to make selection masks for the next edit.
Choose **Inpaint selected area** on an open image to bring up the mask brush.
With automatic size and Preserve framing, prompt edits and inpainting keep the
source dimensions; an explicit size, Pad or Crop remains your choice.

**Models a tool does not have yet.** Each image tool's model picker (upscaler, background
removal, SeedVR2, detection, segmentation, WeVisOne) lists the installed models first, then
every model it could use as **name — Download (size · ~VRAM est.)**. Picking one downloads
it (follow it under Downloads) and selects it when it is in place; upscalers download when
they first run. ComfyUI workflows in the Editor and in Video, Audio and 3D **Process** show
the same size and estimated VRAM for files they still need, which download on the first
run. The VRAM figure is the weights plus working memory, an estimate.
The same applies across the app: Create's depth model, Lotus, ControlNet (SDXL) and union
choices, Krea 2's style LoRA, a model's missing components (Models → Components, with
the total on **Download missing**), Create's upscalers, and Chat's catalogue models
("Download (15.0 GB)" beside their VRAM). A page or Chat media switch with no model for
it says so and links to the matching Models list; LoRA and embedding lists link to Civitai.
Create's SDXL Refiner (Stability's refiner 1.0), reference adapters (FLUX Redux with its
SigCLIP encoder, under the FLUX.1 [dev] non-commercial licence; PhotoMaker v1 for SDXL),
Chat's Vision fallback captioners (Florence-2, BrainBLIP, the PixAI tagger; CLIP
Interrogator's size is approximate) and Settings → Chat's document-search encoder show
the same download sizes. No SDXL GLIGEN or hypernetwork is published to download: put
your own file in models/gligen or models/hypernetworks and it is listed.

- **ControlNet by model family.** Create lists only installed ControlNets the selected model can
  use (read from each file's tensors; a file it cannot tell stays listed), and offers the
  catalogue's ControlNets for that family: SDXL control-LoRAs and union, Flux union (InstantX,
  10 modes) and Union Pro 2.0, Qwen-Image InstantX union and inpaint (the AliMama recipe). The
  Flux ControlNets carry FLUX.1 [dev]'s non-commercial licence.
- **Parts before a Civitai download.** A Civitai checkpoint card shows "+ up to X of parts":
  the text encoder and VAE its workflow loads that are not installed. After the download,
  parts the file already carries (an all-in-one Flux or SDXL checkpoint) are not fetched.

**ComfyUI workflow** is the default Editor action and includes Depth Anything 3, Marigold V2,
BiRefNet and Qwen/Krea edit workflows. **Remove background**, **Upscale selected image** and
**Adjust image** run without a diffusion checkpoint. **Upscale selected image** keeps a cutout
transparent: the upscaler enlarges the colour and the transparency is scaled with it. A result the
Editor refuses (for example one that lost transparency it should keep) is not left in Gallery.
**Compose foreground and background** keeps
the whole background with transparent bands under Preserve or Pad framing; choose **Crop** to fill
the frame. Tick **Composition mask** and paint on the current image (the overlay) to show it
only where painted. **Mask tools** grow or shrink a mask with optional **Tapered corners**, and
**feather** softens it by a separate margin on each edge. Depth, pose and landmark results are guides for a later edit, not finished images.
**Image workspace → Paint and crop** loads the current image into a canvas with a
brush, eraser, colour picker, layers and crop handles. **Apply painting** flattens
what you see, saves it to Gallery and records it as a step that **Undo** takes back.
Opening another image or revision clears this painting canvas.
After **Depth map**, **Use map for editing** restores the photo, attaches the map and
selects an installed reviewed SDXL depth ControlNet for you; write a prompt and run.
After **Select background** or **Generate background** the Editor shows the next step:
choose **Compose foreground and background** to put the subject back on it.
Undo back to the background restores the retained subject for another composition.
With no image model installed, download one from **Models → By task → Text to
image** (not available in offline mode).

SAM segmentation keeps the photo open. Choose returned instances under **Mask selection**
below the result thumbnails, then use **Use result as selection mask** to attach their combined mask for
inpainting. Cutouts remain separate results and cannot become selection masks.
Use **Paint a mask** or **Use attached mask** in the Inpaint controls to switch
between the brush and the attached selection. Switching to the brush starts a
fresh painted mask. Editor Undo and Redo change the image, clear the brush and
restore the latest attached selection only on the image it belongs to. The
brush has its own Undo and Redo for strokes.
To extend a canvas with a compatible checkpoint, leave the brush blank and set the
desired margins under **Power-ups → Inpainting → Extend canvas**. Painted strokes
and attached selection masks keep their own frame. Selecting a different Power-up
releases any attached editing guide. Editor tools use the current image even when
Generate is set to upscale an upload.
**Restore cropped face** processes an already cropped face; it does not detect
and replace faces in a full photo.

Choose **Adjust image** for **Transform**, **Mask** or **Color**, then choose its
operation and press **Run image action**. Transform resizes, crops, pads, rotates,
straightens by any angle (cropped to fit, with no empty corners) or flips. Mask extracts or edits an exact-frame selection. Color blends a
reference, transfers its colors or makes an RGB8 palette. These tools need no
model or prompt. Precision originals use PNG16 or EXR output. After a Mask
result, **Use result as selection mask** restores its original image and attaches
the selection for inpainting; this handoff requires an 8-bit sRGB image and mask.
See adjustments and precision.

- **Transform → Crop to selection** crops to the exact nonzero bounds of an
  opaque grayscale selection in the source frame, without resizing. An empty
  selection is rejected.
- **Color → Text overlay** adds text to an 8-bit sRGB source, including opacity
  over transparent areas. **Morphology** applies erode, dilate and related RGB
  operations while retaining source alpha. **SDR to HDR** expands SDR brightness;
  choose EXR 16-bit or 32-bit float and the **HDR** output color space in its
  contextual output controls. These controls mirror the existing output settings;
  browsing operations does not change the saved choices. See
  color operations and precision.

Ordinary Stable Diffusion checkpoints show **Layout boxes and hypernetwork** under More options.
Both selectors start Off. Expand the section to list local GLIGEN/hypernetwork
files, then use ordered text boxes on a fresh canvas or signed hypernetwork
strength with matching native attention dimensions. See the
layout and attention guide for the
JSON example, configured folders, compatibility checks and exact replay.

- **WeVisOne detection** (**Editor → Image action → Detect objects (WeVisOne)**) draws objects named one per line.
  **WeVisOne matting** (**Matte subject (WeVisOne)**) accepts a subject description and returns a cutout,
  grayscale matte, or overlay. Open a still source image, choose an installed WeVisOne-VL 2B or 4B encoder,
  and run the action. These tools preserve source size and require no diffusion checkpoint or generation prompt.
  See detection and matting.

- **RGB curves** (**Editor → Adjust image → RGB curves**) edits normalized master/red/green/blue control-point
  curves on the graph or coordinate table with monotone cubic or linear interpolation. **GLSL image
  effect** selects Invert RGB, BT.709 grayscale, Posterize, Auto contrast, Auto color, Levels (black point, white point and midtone gamma), Reduce noise,
  Sharpen (AMD RCAS) or Sepia with an amount slider,
  and the photo adjustments Saturation, Vibrance, Exposure, Midtones, Temperature, Tint,
  Hue shift and Vignette with a signed slider where 0 changes nothing. **Adjust image →
  Transform → Resize** offers **AMD FSR** interpolation with an **FSR version** choice: FSR 4, 3 and 2 run on
  supported GPUs once the AMD runtime is built (see the geometry guide), and FSR 1 works on
  any device, including CPU mode.
  These explicit source operations preserve size and alpha and accept at most
  4 megapixels and 4096 pixels per side. CPU mode works without GL. Requested
  acceleration falls back to CPU with a terminal warning when native EGL/GLES
  is unavailable. GL/platform equivalence and rendered visual acceptance remain
  pending. See curves and effects.

- Choose **Blur image**, **Sharpen image**, **Adjust brightness** or **Adjust
  contrast**, add a source and press Generate to apply that filter. The source
  size and alpha are preserved; no model or prompt is needed. Radius must be
  smaller than both image dimensions. These operations stay off until selected.
  See native image filters.

- **Histogram analysis** opens a source-only analysis panel. Press **Analyze
  histogram** to see RGB, luminance and individual channel counts; **Cancel
  analysis** or changing the source discards pending results. This uses stored
  RGB values and counts transparent pixels. It needs no model or prompt and does
  not generate an image. See native histograms.

- **Make image grid** and **Compose images** use ordered image uploads without a
  generation model. Grid fits each whole image into a cell and uses an opaque
  black background. Composition takes a base then an overlay, fits the overlay
  inside its rectangle and supports a white-selects mask or native Porter–Duff
  alpha modes. Select a thumbnail to move it earlier or later. Generate runs once.
  Library's **Start image grid** or **Start image composition** seeds the selected
  original; add further inputs in Editor. Saved defaults and full setup restore
  controls, and require fresh image uploads. See framing, alpha and limits.
- **Main → Size and upscale → Size** lists the selected model's recommended sizes and
  **Custom...**. Custom opens integer **Width** and **Height**, plus **1080p**, **1440p**
  and **4K** shortcuts. **Use model recommended size** restores automatic following.
  Pasting a number replaces the field; pasting `1440x2560` fills both dimensions.
  Out-of-range pastes show local validation without submitting the invalid size.
  A deliberate size survives model refreshes and model switches; **Size details** identifies the recommendation source.
  **Save size** stores a named size for the current profile and image model family.
  Existing profiles retain their saved size; **Save current defaults** remembers the follow setting too.
  New PNGs retain final target intent; older PNGs retain their recorded generation size. For image to image and native editing, the
  source-frame note shows how **Image framing** uses the selected pixel budget; denoise and framing stay
  under your control.
- Image to image with a Denoise slider, and **Native image edit** on checkpoints that can edit images
  (Qwen-Image, Mage Flow, Fibo 2, HiDream O1, MOSS with an edit format, Flux Kontext). Adding an image picks the
  right one automatically; on other checkpoints it falls back to image to image. A low Denoise (0.35) keeps the
  picture and changes its rendering, 0.55 keeps the composition, 0.8 mostly follows the prompt. Lettering in the
  source comes out garbled at low and middle values: paint it out first, or use an edit model.
- With Qwen Image 2.1, load the source in **Main** and turn on **Localized edit**.
  Paint the region red and describe the change. **Paint guide** shows the region to Qwen;
  **Mask** also preserves the source outside the brush stroke. See
  localized edits and native background removal.
- Identified Qwen Image Layered checkpoints expose **Qwen Layered**: choose the **Image to split
  into layers** (required) and the number of **Output layers**. Layers come out at the official
  workflow's size (longest side 640 px, the source's aspect kept). **Image count** still controls
  independent runs. Use PNG or EXR, keep automatic upscaling off and describe the overall scene.
  See the Layered workflow for output order and replay.
- **ControlNet / T2I adapter** uses a supplied guide; Canny, Depth, Sketch and Recolour keep their
  existing processors and strength/start/end controls. Select a compatible local file under the tool.
  **Automatic** retains the stock SDXL control presets. Other supported native families require an
  explicit local model. Files with unknown compatibility are labelled and require deliberate selection;
  incompatible files are excluded. Refresh lists newly installed files. Saved tool presets and Library
  metadata retain the selected file; changed or missing files need a new selection. Inpainting and
  background removal remain separate tools.
- Depth, surface normals, whole-body pose and albedo are ComfyUI workflows under
  **Editor → ComfyUI workflow** (Lotus depth, Depth Anything 3, MoGe, Marigold, SDPose);
  their files download on the first run. Upload a normal map from them as a ControlNet
  guide with its declared OpenGL or DirectX convention.
- **Face landmarks** offers **Landmark overlay** or **Face region mask**. Select **All face regions** or **Custom regions** to
  build a mask; **Use result as selection mask** restores the original image and
  its alpha with the retained soft selection. This handoff requires an 8-bit sRGB
  source and mask. It preserves the source image size and alpha and uses its own
  model, independently of the generation checkpoint, prompt and sampler.
- Upscaling is the **Upscale** switch in **Main → Size and upscale**; its options appear when it is on.
  Choose **2×** or **4×** to filter models by their actual native factor; **All native factors** exposes
  compatible specialist factors. Selecting a model can acquire its registered file on first use. The
  size you choose is the size that is generated, and upscaling multiplies it: **Output size** shows, for
  example, `1024 × 1024 (after 2×: 2048 × 2048)`. The **1080p**, **1440p** and **4K** shortcuts and the
  API instead name the final file size: 1920 × 1080 at 2× generates 960 × 540 content, removes only
  native alignment padding, then enlarges it to Full HD; odd targets use uniform fitting and padding
  to retain every edge. This is separate from latent/diffusion upscale workflows.
  **Input image only** skips generation and preserves source size × factor while recommended-size
  following is enabled. Choose a target manually to uniformly fit the upload with padding; alpha and
  the original upload remain intact. Masked edits and source-preserving generation keep their own geometry.
  **Saved settings (PNG)** is at the bottom of Generation; its active-preset notice stays near the model.
- **Detect objects** uses an installed RT-DETR v4 checkpoint to draw object boxes.
  **Segment (SAM)** uses SAM 3 or 3.1. **Segment by** chooses the prompt: **Points** (click the
  image to add points to keep or exclude), **Boxes** (drag a box around each object) or
  **Text (SAM 3)** (categories such as `person:2, dog`). Boxes and text take a maximum number of
  instances and can return one image per object. Then choose a transparent cutout or
  black-and-white mask.
  **Undo last point** and **Clear points** affect only the markers. The separate
  marker preview leaves the input pixels intact; replacing the input clears its
  points. Advanced coordinates are source-image pixels, with at most 256 points
  of each kind. These tools use the selected local utility model, independently
  of the generation model, prompt and sampler. They do not download weights.
  **Refresh All Files** keeps the selected utility and its contextual controls.
- In **Images**, drop an image on the main image with an empty prompt to reuse its saved prompt text.
  **Editor** uploads keep the edit instruction untouched. Uploading never starts image description. **Prompt tools → Describe image**
  explicitly describes the current image using the engine selected in Settings; **Undo description**
  restores the previous prompt while protecting later edits.

## Generations and metadata

- **Sampling** lets you edit Steps, CFG, Sampler, Scheduler and Clip skip directly.
  Editing a value switches to **Own settings**. Use the reset button beside a
  changed value to restore its model default.
- **Power-ups → Reference adapter** adds a separate reference image: StyleAdapter for SD1,
  Redux for Flux, or PhotoMaker for SDXL. Choose installed local adapter/vision files (PhotoMaker uses
  its native identity encoding without a vision encoder or strength slider); no download
  starts here. PhotoMaker needs a prompt such as `portrait of person photomaker`. This reference
  does not select image-to-image or change your canvas. Library replay asks for a new reference.
  See the native adapter guide for supported files.

- **Generation → More options → Saved settings (PNG)** reuses a RuinedFooocus PNG's model/LoRAs, sampling and/or size for each
  generation while keeping your current prompt. Clear the preset to return to your controls. Choose the
  groups in **Images → Main → Saved settings (PNG)**; **Save current defaults** instead remembers
  your choices for the next launch.
- Full generation settings are embedded in each PNG. Uploading one on the main image fills an
  empty prompt with its rendered prompt, falling back to its original prompt when needed; it
  does not change the selected model or other controls. Plain-text PNG parameters remain text.
  Use **Saved settings (PNG)** or Gallery's **Reuse full setup** to restore settings deliberately.
  **Details** shows the metadata; pasting its JSON into the prompt box also reuses the saved setup.
- `Ctrl+Enter` generates; **Stop** or `Esc` stops this workspace's job (`Esc` in a text field,
  an open list or a dialog only closes or leaves it). A job in another workspace or from an API
  client keeps running, shows only in its own workspace and in the sidebar, and doesn't block
  Generate: a new job waits behind it. Image number `0` keeps making images, each with the next seed, until you press **Stop**.
- **Pause**, under **Stop** while a job runs, holds it at its next sampling step with its
  models still loaded, so nothing else can use that memory meanwhile; **Resume** continues
  where it stopped, and **Stop** still cancels a paused job. The API offers the same through
  `POST /api/v1/generation/jobs/{id}/pause` and `/resume`.
- While a job runs, the desktop app's taskbar button fills with its progress (amber
  while paused) and the window title reads, for example, **42% · RuinedFooocus**; a
  browser tab shows the same title. A finished result says how long it took.
  A seed of `-1` is random.
- **Gallery** searches earlier generations and keeps every output accessible. Search, refresh, and slideshow
  controls sit above the thumbnail grid. The grid uses cached WebP
  thumbnails for large still images. Select a thumbnail to inspect the original's metadata and enable
  **Open in Editor** and other image actions. The compact pager
  shows current/total pages and disables unavailable directions. Select an image to work in its separate
  **Gallery draft**. **Use prompt** and **Reuse full setup** fill that local draft; missing or mismatched
  resources are reported. If a saved setup no longer matches the selected image, reuse its setup or choose
  **Use current sampling settings** to clear the saved setup while keeping local text/source.
  **Paste generation parameters** takes the parameters text other tools write (Civitai's "copy
  generation data", Forge, A1111 and many ComfyUI exports): the prompt, the **Negative prompt:** block
  and the settings line that starts with **Steps:**. **Use pasted setup** fills the Images workspace with the prompt,
  negative prompt, steps, CFG, sampler, scheduler, seed, size and clip skip, switches to Own settings
  and selects the named model when it is installed, matched by file name and, when given, the hash
  (Civitai's short 10-character hash works). PNGs that carry such text in Gallery also work with
  **Reuse full setup**. Hires fix, ADetailer and other extensions in the text are ignored, and the
  same settings do not guarantee an identical image: GPUs, sampler noise and the generator's own
  seeding (for example Civitai's separate "Global Seed") can change details.
  **Edit image**, **Inpaint**, **Upscale** and **Remove background** select local
  actions. Gallery **Upscale** uses the selected upscaler's scale automatically. Choose **Custom** under
  **Output size** to enter exact dimensions. Change the local prompt/model/tool settings and press **Run**
  explicitly. Its result and original
  downloads remain in Gallery, and its **Stop** affects only that job, including while the job is still
  being prepared: it then never starts and the page shows "Stopped.". Browsing another image prepares a
  separate next draft without cancelling the accepted job. **Open result in Editor** opens its completed
  image history. **Open in Editor**, **Start image grid** and **Start image composition**
  remain explicit navigation choices. The workspace keeps its current draft while you work locally in Gallery.
  The separate **Slideshow** fits complete images within the screen and reads one image at a time from the
  local Gallery index. It works offline. Thumbnail size and cleanup are under
  [Settings → Maintenance → Cache storage](settings.md#cache-storage).
- **Editor** offers **Open current image**, **Latest generated** and **Choose from Gallery** above the preview.
  Choose or upload an image, select **Edit with a prompt**, enter the change and choose a model, then
  **Edit image**. Run opens the displayed image automatically; **Open current image** is optional.
  **Edit strength** starts at 0.3 and stays independent of ControlNet strength. The selected model determines
  how the change is applied. With ordinary models like Janku and Anima, describe what you want to see.
  The image supplies the starting composition and the current prompt guides the redraw. Mask a small area
  with **Inpaint selected area** to keep the rest of the image. **Mask expansion** adds room around the
  selection to blend the edit.
  Latest imports the accepted final generation/edit image with its selected
  batch identity; maps, masks, helpers and previews do not replace that shortcut. Those outputs remain accessible
  in Gallery and their explicit guide actions. Choose from Gallery opens a bounded picker inside Editor, using
  the original file rather than thumbnail pixels. Changed or missing selections must be chosen again.
  **Gallery → Open in Editor** restores the selected original, chosen rendered/original prompt and available
  saved model through the draft guard. Auto sizing uses the original dimensions; manual targets remain yours.
  **Undo**, **Redo** and **Reopen image history** move through completed results without regeneration.
  Source/history adoption defers while an accepted job owns the Editor terminal: finish it or use **Stop**,
  then retry. Typing changes the next draft without cancelling the captured job. Failed operations retain the
  current image/history and draft. Precision originals and alpha stay unchanged; any required working
  image is prepared automatically.
- To replace a background, open the foreground, choose **Remove background**, then explicitly select
  **Select background** with a background file or **Generate background** with your prompt. Choose
  **Compose foreground and background**, then **Edit selected image** and **Upscale selected image**
  as needed. Each Run performs only the selected step. Background removal and composition keep their
  source canvas; Compose also accepts a background file directly with the current foreground in one Run.
  An edit-size change requires explicit Pad or Crop. Upscale starts with a 2× general upscaler and doubles
  the source frame when Auto size is enabled; an explicit model and manual target remain yours.
  **Action inputs** opens for the selected action and accepts an exact-frame grayscale mask, union/instance selection and
  explicit inversion; the existing painted inpaint editor also works. A new source/result needs a new mask.
  **Check resources** is optional and reports captured resources without downloading or generating.
- Custom generation-complete sounds are currently unavailable.

## Chat

### Finding chat and vision models (Models → Chat → Discover)

- **Chat models** talk, write and use tools; **Vision models** are made to read pictures
  (Qwen-VL, SmolVLM, LLaVA...) and are kept apart, in the vision folder, for Chat's Vision
  fallback and Image to prompt. A chat model can still see: its **Vision** badge says so.
- Feeds: **Curated** (LM Studio's builds, published as lmstudio-community on Hugging Face),
  **Newest**, **Trending**; typing in the search box searches all of Hugging Face's GGUF models.
- Badges come from the model itself: **Tools** when its chat template takes tool calls (Chat
  can then make images, video and audio), **Vision** when the repository ships a vision
  projector, **Reasoning** when the template thinks before answering.
- Opening a model lists every quantization with its size, the memory it needs (weights,
  projector and an 8K-context cache) and whether it fits this PC: on the GPU, partly on the
  GPU (slower), CPU only, or too large. The best quality that fits the GPU is marked
  **Recommended**. Split files download together; a vision model's projector comes along and
  Chat's **Projector: Auto** pairs it (a `.gguf.json` beside the model records the pair).
- Chat's model list groups installed chat models, installed vision models and the two
  catalogues, each entry with its Tools, Vision and Reasoning marks.

- The bar above the conversation holds the chat model, the vision projector (Auto), **Load**, the
  assistant with **Edit** (pencil) and **New** (+), the image mode (**Text**, **Preview**, **Run**),
  **New chat**, **Sampling** and **Unload**. Sending a message loads the selected model when it
  is not loaded yet.
- Replies render as Markdown: headings, lists, tables, code and links. HTML that models put in
  replies (for example `<br>` in a table cell) is cleaned first, so a reply cannot run script.
  Reasoning appears in a collapsed **Thinking process** box.
- Attach images and documents with the two buttons beside the message box. Documents keep their
  own file name, which the reply cites (`[D1] notes.md`).
- Local GGUF chat models on llama.cpp, using Vulkan, ROCm, CUDA or CPU (**Settings → Hardware & Runtime**).
  Explicit CPU requests skip the device-enumeration preflight.
- **Settings → Hardware & Runtime → Local Chat Runtime (llama.cpp) → Chat model diagnostics** retains file/source and sampling refresh, last-session
  state and distinct current initialized identity, requested/effective configuration and observed placement.
  Unknown placement stays unavailable. File-presence refresh checks configured paths and sizes without loading
  or downloading weights. Text and automatic vision bundles keep separate missing payload totals; size mismatches
  stay unresolved, and custom/disabled projectors do not inherit automatic bundle totals.
- Use **New** or **Edit** beside the Assistant picker, enter a name and system prompt, then **Save**.
  Saving preserves your current conversation, message draft and model; select the saved assistant to use it.
  Upload an optional assistant image; otherwise the General chat image is used. **Delete** asks for confirmation.
  General chat can be renamed and keeps its protected identity and empty default system prompt.
  Existing `assistants` folders, legacy `chatbots` entries and
  SillyTavern character cards remain available; bundled assistants live under `ruinedfooocus/resources/assistants`.
  Select **General chat** for a conversation without a character persona. See [saved assistants](chat-assistants.md)
  for Save as, startup selection and conflict handling.
- **What Chat may make:** the top bar's row **Image · Video · 3D · Audio** switches each kind on
  by itself; with none on, Chat only talks. **Image** makes or edits a picture when you ask.
  With **Draft only** (beside **Image** while it is on), Chat writes the prompt instead and the
  reply offers **Apply prompt to Images**. The same row holds **Vision** and **Review**.
- **Chat vision:** Attach images with **Attach latest generated image**, **Attach image from Gallery** or **Attach image**.
  Models with a matching GGUF vision projector inspect images directly; text-only models use the selected
  **Vision fallback** under **Sampling** (**Auto**, an installed Vision LLM GGUF, or **Florence-2**,
  **Florence-2 Large**, **BrainBLIP**, **Anime tagger (PixAI)** or **CLIP**). Choose **Standard (1024 px)**
  or **High detail (2048 px)** under **Image detail**.
- **Which models can make images:** any Chat model whose own chat template takes tools (Qwen 3.5,
  Gemma, Mistral, GPT-OSS and others), also one RF has no profile for and after a llama.cpp
  update. A custom `--chat-template` keeps tools off. The console says on each turn whether image
  tools are on and, if not, why (`[Chat] Image tools: ...`).
- **Review:** with **Review** on (beside **Vision**; it needs **Image** on without **Draft only**),
  after Chat makes an image the model looks at
  it and says in a sentence or two whether it matches your request and, if not, the one change that
  would fix it. A model with a vision projector sees the image itself (it is loaded again with its
  projector, even after a text-only message); a text-only model gets the **Vision fallback** model's
  description; with neither, there is no review. The review adds one model load after the image.
- **Video, 3D, music and speech from Chat:** with **Video**, **3D** or **Audio** on and a Chat model
  that supports tool calls (GPT-OSS, Qwen 3.5 and others), Chat can also start a video, a 3D
  model or audio (music, sound or speech) when you ask for one. It is told which models are
  installed for each and what each needs (a prompt, a picture, or both), picks one and writes
  its prompt; for speech the prompt is the exact words. A model that needs a picture uses the
  picture attached to your message, or the latest generated image. The job shows in the reply
  as it runs, then as a player or 3D viewer with **Open in Editor**. Each kind is offered only
  while its switch is on; the tool describes a bounded set of the installed models (all of them
  can still be named), so many installed models do not fill a small context. Assistants
  connected over MCP get the same tools by the same names (`generate_video`, `generate_3d`,
  `generate_audio`), sending a picture as `image_base64`; MCP never uses your latest image.
- **Attach files** displays accepted extensions (`.txt`, `.md`, `.csv`, `.json`, `.pdf`, `.docx` and `.rag` when
  the configured parser supports them), up to four files of 256 KiB each, and `.rag` alone. Ready files keep
  Remove/export.
- Mandatory reasoning models show only supported Effort choices; their inapplicable computation selector is
  hidden. **Show reasoning** is display-only and never disables native reasoning.
- **Settings → Hardware & Runtime → Local Chat Runtime (llama.cpp)** has **Enable MoE cache CPU share**
  enabled by default with a saved share of **0.5**. Save and reload Chat to apply changes.
  The selected native executable must support the option; it does not move experts to RAM or choose a cache size.
  Full GPU loads keep the preference dormant. Passing a supported option does not prove CPU cache-miss execution;
  see the [MoE cache contract](integrations/llama-moe-cache.md).

## Settings and access

In the desktop app, dropping an image file onto the window opens it in the Editor.
Starting the app again while it runs brings the open window forward instead of
starting a second backend. The window keeps its size and position between
launches, and a finished or failed generation shows a system notification while
the window is in the background.

- Defaults for the UI in `settings/settings.json`, custom resolutions in `settings/resolutions.json`, custom
  performance presets, UI themes and [UI translations](localization.md).
- **Images → Main → Save current defaults** stores the selected model, prompt, styles, LoRAs, size, seed and sampling
  choices for the next launch. It never stores uploads or a previous generated image. Clear an active generation
  preset before saving. Prompt rewrite offers Preview, Apply and Undo, protecting later edits to your prompt.
- **Settings → Hardware & Runtime** lists detected GPUs, selects the compute backend for image generation, Chat (`llama.cpp`) and background removal, and provides a single **Use CPU for everything** switch.
- **Auto** follows the native device, memory and precision policy. Explicit CPU
  choices remain authoritative. Image adjustments and Face report why an
  operation uses CPU; supported accelerator failures can retry once with fresh
  CPU data or models. Face recovery requires native CPU offloading;
  explicit GPU-only mode can prevent it. Disable GPU-only and use Auto, or restart
  with `--cpu`, then submit again. Recovery does not save a new backend choice. See
  image utility devices and CPU recovery.
  Captioning and Chat text embeddings explain their CPU route
  separately in auxiliary fallback reasons.
- Model weights load on demand. **Settings → Hardware & Runtime → ComfyUI Compute & VRAM → Preload image model** optionally
  loads the selected image model during startup.
- **Settings → API & Security** opens RF to your network, turns on the API and MCP, and manages
  accounts (owner or guest), API keys, live connections and blocked addresses. For a single run,
  `--listen` with `--auth user/password` (or `RF_UI_AUTH`) does the same for the network, `--guest`
  starts a restricted, generation-only page, and `--nobrowser` skips opening a browser.
- The OpenAI-compatible API (`--api` or the setting) needs a key when listening beyond localhost:
  create one in API & Security, or pass `--api-key` (or `RF_API_KEY`). Native REST endpoints live under `/api/v1/*` alongside `/api/openapi.json` and `/api/docs`. A prompt filter matches saved positive prompts,
  including plain-text PNG metadata. Use an empty filter to browse outputs without prompt metadata.
  Invalid `/v1` and `/tools` requests return one
  `field — problem` message without echoing the request.
  Request bodies are capped at 64 MiB for Chat and 96 MiB for image generation
  under both mounts. Other API POST routes use a 71,048,576-byte cap. Image edits
  also enforce their existing per-file limits. A request over its body limit
  returns HTTP 413.
- Reinstall, repair and PyTorch freeze markers are described in [runtimes and troubleshooting](runtime-and-troubleshooting.md).

## Preview without generating

The local `/last_image` preview preserves image dimensions by default. Supply
`w` or `h` to resize proportionally, or both to crop to the requested frame.
Preview sizes are limited to 16,384 pixels per side and 16,777,216 pixels overall.
The `format` parameter selects PNG (default), JPEG, WebP, AVIF, GIF, BMP, TIFF or ICO.

1. **Random Prompt:** open Images → Prompt tools → One Button Prompt and click **Generate prompt**, with an optional subject. Its quick defaults do not reuse configurable One Button state or call Chat. Prompt options contains seed and append mode. Undo restores your previous draft.
2. **One Button Prompt:** choose a preset, optionally enter a subject and click **Generate prompt**. Choose Custom for advanced controls; Format and enhancement contains optional model-aware format and local Chat enhancement. If you edited the draft while a result was being built, it appears as Pending prompt with Apply result or Dismiss result. The main **Generate** remains the separate image action. Applying a generated draft turns off automatic prompt replacement so the image uses that draft.
3. **Styles:** choose a category and real styles (headings cannot be selected), Preview, then Bake into prompt if desired. Inspect the result before Generate.
4. **Variations:** put up to nine parent prompts in the prompt box separated by `---`, choose Use current prompts as parents, select a parent and Preview variations. Select an indexed candidate; Apply changes text only.
5. **Gallery:** select a result and use Original/Rendered prompt or Reuse full setup in its local draft; the workspace stays unchanged. Choose a local action without running inference during navigation-only checks. Open in Editor explicitly and check original dimensions/history. Try selecting another thumbnail and opening it during a refresh. Changing page or search starts a new selection. In Editor, check Latest generated and Choose from Gallery, including a technical output that must not replace Latest. PNG metadata cannot reconstruct absent uploads or masks.
6. **Power-ups:** choose Image to image, input a reference and set denoise/framing. Preserve source proportions; explicit padded sizing fits uniformly. The tool is configured now; Generate executes it later.

Random Prompt, One Button, Random Style, seed randomness, wildcards, prompt variations and optional LLM enhancement are distinct operations. See [prompt data](prompt-data.md) for their data ownership. No preview action is a claim of final image quality.
