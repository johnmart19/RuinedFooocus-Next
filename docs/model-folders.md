# Model folders

## Layout: by media, then by type

Models are kept by what they make:

```text
models/
  images/  checkpoints  diffusion_models  loras  embeddings  text_encoders  vae
           controlnet  model_patches  clip_vision  upscale_models ...
  video/   diffusion_models  loras  text_encoders  vae  clip_vision  upscale_models
           frame_interpolation ...
  audio/   checkpoints  diffusion_models  loras  text_encoders  vae  audio_cpp ...
  3d/      checkpoints  diffusion_models  loras  vae  clip_vision ...
  chat/        llm (llama.cpp)  vision (projectors)  rag_embeddings (document search)
  autodetect/  drop any model file here
```

- **Every media folder of a type is searched for that type.** ComfyUI sees
  `images/loras`, `video/loras`, `audio/loras`, `3d/loras` and the old flat
  `loras` as one list. A text encoder a video model brought along also serves an
  image model, without a second copy.
- **Downloads go to their media folder.** A ComfyUI template's files go to the
  media of its template group (Video templates to `video/...`). A Civitai or
  Hugging Face model goes by its base model or family (Wan to `video`, ACE-Step to
  `audio`, Hunyuan3D to `3d`, the rest to `images`). **Download from URL** uses the
  Models tab it was opened from.
- **Chat** keeps its models in `chat/llm`, `chat/vision` and
  `chat/rag_embeddings`; Diffusers bundles go to `images/diffusers` and their
  cache to `cache/diffusers`. Until **Sort into media folders** moves them, the
  old `models/llm` and similar keep working.
- **audio.cpp** keeps its packages in `audio/audio_cpp`. While they are still in
  the old `models/audio_cpp`, it keeps using that folder.
- **Custom folders** set under Settings → Profiles & Storage keep their priority and get the
  same media folders inside them: a LoRA folder `E:/Loras` becomes `E:/Loras/video`,
  `E:/Loras/images` and so on, and downloads go there when it comes first.
- **A folder for one media** (for example only image checkpoints) is searched instead of
  `models/images/checkpoints`, or beside it when both are listed. Downloads and Autodetect for that media go
  into its first folder. Sorting never moves files out of it or into it.
- **Folders sorting leaves alone:** any other folder named in Settings that is inside a sorted one, a folder of
  your own in `models` whose name is no model type, and an old folder that is a link or junction to another drive.
- **Sorting is automatic.** A few seconds after start, and then every minute while
  no job runs, files in the old flat folders (`models/loras` and so on) and in
  custom folders move to their media folders; old folders left empty are removed.
  Turn this off under **Settings → Profiles & Storage → Sort models into media
  folders automatically**, for example when another program uses the same custom
  folders. **Models → Sort into media folders** shows the same moves and runs them
  at once. Moves on the same drive copy nothing; a file in use stays where it is
  and keeps working; an existing file of the same name is never overwritten.
  A model moves together with its preview, info and other parts, or not at all; a
  file that belongs to no model stays.
- **Long paths on Windows.** Without Windows' long paths setting, a path over 259
  characters can't be opened. A move whose new path would be too long is skipped
  and reported; a download then goes to a shorter folder of the same type, or
  explains how to turn long paths on (Windows Settings → System → For developers).

## Autodetect

Drop any model file, under any name, into `models/autodetect` (the older
`models/inbox` is watched too). RF works out its type and media and moves it to
`models/<media>/<type>`, usually within ten seconds:

- **Type:** a catalogue checksum, or the file's own weights: a LoRA (also LyCORIS
  LoCon, LoHa and LoKr), embedding, ControlNet, VAE, text encoder, background
  remover, upscaler (what ComfyUI's upscale loader reads) or image/video model. A
  legacy `.pt` hypernetwork is recognised from its structure without running its
  code; other legacy Torch files need a publisher checksum.
- **Media:** the ComfyUI templates that load a file of that name; for LoRAs and
  embeddings, the base model Civitai gives for the file's checksum (online); the
  file's own weights, which ComfyUI's model detection reads (a renamed or
  user-made Anima checkpoint is still Anima, so it goes to `images`), the
  training metadata of a LoRA, the architecture of a GGUF file; then its name.

A file whose type can't be told, or that RF has no use for, stays in `autodetect`
and the console says why: an AnimateDiff motion module or motion LoRA (the bundled
ComfyUI has no loader for them), an Ultralytics YOLO detector, a VAE in a layout
ComfyUI can't load, or an unknown model. Partial downloads (`.crdownload`) are
ignored, and a file is moved only after two scans saw it unchanged.

Chat GGUF files go to `models/chat`: models to `llm`, vision projectors
(`mmproj-*`) to `vision`, and speculative-decoding drafters (`dflash-*` and
similar) to `llm`. A projector with a generic name (Unsloth's `mmproj-F16.gguf`)
is renamed from the model name in its header (`mmproj-Qwen4-35B-A3B-F16.gguf`),
so it pairs with its model and the next generic one does not collide. A split GGUF (`name-00001-of-00002.gguf` ...) moves as one set
once every part is there and unchanged; until then the first part says which
parts it is waiting for, and later parts say they move with the first. Other
split formats (safetensors shards without an index) stay in `autodetect`. A folder that Settings
names for a kind of file and that lies inside Autodetect's folder is left alone.
To test: drop a two-part GGUF; nothing moves until both parts are complete, then
both arrive in `models/chat/llm` together and Chat lists the model once.

Startup and model scans create missing default folders, also when one is deleted while the app is
open. They create empty folders, not deleted weights, and never replace existing files.
**Models → Refresh** scans the folders again.

Missing custom model locations remain unavailable until their drive or folder is
restored. Downloads reject a missing custom root, including one removed after a
request was queued. Automatic recovery rejects links/reparse points in owned
folders and reports permission errors; it never recreates an absent data-root mount.
Legacy aliases remain searchable without being recreated. Chat retrieval encoders
use the separate `models/chat/rag_embeddings` directory, not image textual inversions.

`geometry_estimation` holds Depth Anything 3 and the Lotus depth checkpoint that
ControlNet depth preprocessing can use (with a compatible SD VAE). The `detection`
folder holds the MediaPipe face landmarker bundle for still facial overlays.
RT-DETR/SAM retain their existing checkpoint/diffusion utility roots. ComfyUI's
own depth, normal, pose and albedo workflows keep their files in ComfyUI's folders. See
still geometry utilities.

Any other model folder ComfyUI defines (for example `frame_interpolation`, and the
ones later ComfyUI releases add) is `models/<name>`: RF registers it with ComfyUI
and downloads template files there, without a setting of its own.

`audio_cpp` holds audio.cpp's model packages (**Models → Download → Audio → audio.cpp**), each in the
folder its audio.cpp spec names.

`model_patches` holds the patches ComfyUI templates load (Anima LLLite, Z-Image Fun,
Qwen DiffSynth) and Qwen Image 2.1 Union.

Local GLIGEN weights use `models/images/gligen`; native nested Torch hypernetworks use
`models/images/hypernetworks`. Their folders are set under **Settings → Profiles & Storage**. With a file there,
Images shows **GLIGEN Grounded Layout** (From image) and **Hypernetwork** (Images → Models → Components) for SDXL models.

The image loader uses the pinned ComfyUI backend. The default layout follows
its canonical `text_encoders`, `diffusion_models` and `embeddings` names while
continuing to find files in the old locations. Files already in model folders
stay where they are. Use the folders below or drop files into `models/autodetect`.
Startup creates missing model directories. Source
distributions include the folder README, with no bundled placement markers or weights.

| Folder under `models/` | Purpose and application support                                                                                                                                          |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `checkpoints`          | Complete supported image checkpoints; existing diffusion-only models here still work.                                                                                    |
| `diffusion_models`     | Supported image diffusion-only weights, including image GGUF models. They appear in the same Models browser as checkpoints and need matching external text encoders/VAE. |
| `diffusers`            | Local image bundles with `model_index.json` and supported component files. Use **Models → Refresh** to discover them.                                                    |
| `text_encoders`        | Canonical location for image-model text encoders. The profile key and download catalog identity remain `path_clip`.                                                      |
| `vae`                  | Matching external image VAEs. Pixel-space image models do not require one.                                                                                               |
| `clip_vision`          | Native still-image StyleAdapter/Redux vision towers and other explicitly compatible reference workflows.                                                                 |
| `style_models`         | Native StyleAdapter and Redux weights, validated separately from their vision towers.                                                                                    |
| `photomaker`           | Native PhotoMaker SDXL weights with its explicit trigger/token contract.                                                                                                 |
| `loras`                | Adapters selected in Images, including typed GGUF LoRAs, applied through native image-model and text-encoder loaders.                                                    |
| `embeddings`           | Textual-inversion embeddings used through `embedding:filename` with a compatible text encoder.                                                                           |
| `controlnet`           | Models used by the existing canny, depth, recolour and sketch guidance workflows.                                                                                        |
| `model_patches`        | Compatible safetensors patches for Qwen Image 2.1 Fun ControlNet Union.                                                                                                  |
| `geometry_estimation`  | Depth Anything 3 small/base weights for automatic depth preprocessing.                                                                                                   |
| `background_removal`   | Compatible BiRefNet `.safetensors` or `.sft` weights for [Edit & Inpaint → Remove background](integrations/gpu-background-removal.md).                                   |
| `upscale_models`       | Image upscalers used by existing image upscaling controls.                                                                                                               |
| `vae_approx`           | Native approximate preview decoders and explicit full encoder/decoder pairs; see the paired codec guide.                                                                 |
| `llm`                  | Local Chat and optional prompt-rewrite GGUF weights, handled by the separate llama.cpp runtime.                                                                          |
| `autodetect`           | Drop any model file here; it moves to its media and type folder. See [Autodetect](#autodetect).                                                                          |

## Finding and downloading models

On the **Models** page choose **Installed** or **Download**, then the kind: **Images**, **Video**, **3D**, **Audio** or
**Chat**.

**Installed** lists the files on this PC. Search, choose a type, and view them as **Cards** or **Compact**. **Refresh**
scans the folders again without loading weights. Select a file for its details:

- **Trigger words** of a LoRA or embedding.
- For a checkpoint: **Find LoRAs for this model** (opens Civitai for its family), **Inspect & check weights**,
  **Create optimized / quantized copy**, **Compare on this PC** and **Components**.

**Download** offers these, chosen under **Source** on the right:

| Tab           | Sources                                                                                                     |
| ------------- | ----------------------------------------------------------------------------------------------------------- |
| Images, Video | **Recommended** (the models ComfyUI's official templates use, by task) and **Civitai**                      |
| 3D            | **Recommended**                                                                                             |
| Audio         | **Recommended** and **audio.cpp**                                                                           |
| Chat          | **Discover** (GGUF models on Hugging Face) and **Recommended** (RF's own list, each with its quantizations) |

**Download from URL** takes a direct link to a file or a Civitai link, and the folder to save it in.

A download never changes the selected model. A model that needs other files (text encoder, VAE, vision projector)
brings those you do not have. **Downloads** shows progress, speed, **Pause**, **Resume** and **Stop**; an interrupted
transfer can be retried. A file is checked against the publisher's SHA-256, when one is published, before it appears in
its folder, and a file of the same name with another size is not replaced. Offline, nothing downloads; installed files
stay usable.

Choose the downloaded model in its workspace or in Chat. Published file size is not the RAM or VRAM a model needs; where
RF can estimate the VRAM, the card shows it.

### Actual folder consumers

The catalogue uses `PathManager.get_model_folders`; it introduces no new folder
authority. Existing canonical/legacy root ordering, custom roots and collisions
stay governed by `core/model_folders.py` and the local model index.

| Root/category                                             | Actual consumer                                                                                                                          |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `checkpoints`, `diffusion_models` (`unet` alias)          | `features/models/model_handler.py` local checkpoint index; `backends/comfy/model_paths.py` native registration; frozen image preparation |
| `text_encoders` (`clip` alias), `vae`                     | Contextual component inventory and captured image preparation; native model loaders                                                      |
| `loras`, `embeddings` (`embedding` alias)                 | Existing adapter cards and native image/text-encoder paths                                                                               |
| `controlnet` (`t2i_adapter` alias), `geometry_estimation` | Captured image guidance/depth assets and native ControlNet/depth consumers                                                               |
| `model_patches`                                           | Captured Qwen Image 2.1 Union assets loaded through the pinned ComfyUI model-patch registry                                              |
| `background_removal`                                      | Native BiRefNet selection, preparation and foreground masks                                                                              |
| `upscale_models`                                          | Shared image upscaling controls, captured preparation and native `UpscaleModelLoader`                                                    |
| `vae_approx`                                              | Sampling previews through ComfyUI's preview decoder                                                                                      |
| `llm`, `vision`                                           | Chat local model/projector discovery and captured Chat preparation; source qualification remains separate                                |
| `clip_vision`, `style_models`, `photomaker`               | Captured native still-image reference adapters; each reader validates its own dimensions and compatible base family                      |
| `latent_upscale_models`                                   | Existing video pipelines; still-image native latent-upscaler contracts remain a separate review queue                                    |
| `faceswap`                                                | Retained legacy catalogue/root; a restoration weight's presence does not establish a callable restoration workflow                       |
| `diffusers`, `diffusers_cache`                            | Local bundle discovery and captured component files, plus the separate converted bundle cache                                            |
| `inbox`                                                   | The running app scans this root and uses the first configured destination for each identified model category.                            |

`PathManager.preparation_request` now joins an exact registered source tuple with
published size/checksum evidence, so legacy preparation and the catalogue submit
identical requests for the same destination. Conflicting explicit size/hash or a
changed download tuple is rejected; registry metadata never silently overrides it.
Bundled annotations use a versioned resource index
over family, artifact-role and lazy qualification files. Download tuples keep their
existing catalogue locations; source support and exact-artifact qualification stay
separate.
The native core catalogue adds
immutable image-model tuples with explicit native family/variant, bundled or
external components and applicable defaults. Published payload size and header
classification remain separate from local installation and hardware qualification.
The shared service retains atomic publication, resume, integrity checks and file
leases.

**Images → From image** lists installed ControlNet and T2I adapter files from the ordered
`controlnet` roots, including the existing `t2i_adapter` alias. Safetensors headers are
matched to the pinned native loader branches; torch containers stay explicitly
unverified until selected and loaded with the native safe reader. Filenames and
quantization labels never qualify a control family. Automatic retains only the stock
SDXL presets. Explicit choices freeze their resolved path and signature before queueing;
root changes, replacement files and incompatible families are rejected instead of
silently substituted. The control cache includes the primary checkpoint, LoRA state and
patcher identity because native difference controls can incorporate the current model
weights. Sampling still uses native `comfy.controlnet.load_controlnet` and
`ControlNetApplyAdvanced`; no new device or download service is introduced. Real
control-model execution remains a separate acceptance gate.

## How Autodetect sorts

Drop finished files into `models/autodetect`,
or use the folder set as **Inbox** under Settings. Sorting starts with the app and normally notices a new file
within two scans, about ten seconds before any file or network processing.
The sorter uses exact catalogue checksums and recognized model headers.
With online model metadata enabled, it can also ask Civitai about an
unidentified file by SHA-256. Local identification works offline.

Recognized files and their matching previews, captions and metadata move
together. The sorter uses the first configured folder for the category and
keeps the filename. It keeps subfolders for categories that scan them. **Models → Refresh**
shows newly sorted files. An
occupied destination, incomplete file or uncertain category leaves the file
in `autodetect`. Place split weights and complete Diffusers bundles in their
documented folders. Use a model's own destination when you already know it.

A download goes to the folder of the model itself, whichever page asked for it: Qwen
Image Edit used by a 3D workflow still goes to `images`.

## Model Library

Settings → Model Library lists every model file in the model folders, with audio.cpp
models, chat drafters and vision projectors, helper models, and copies RF never loads
because another file has the same name (`library_files.py`). Each file shows
where it is, what kind of model it is, its family, size and SHA-256. It also
shows which models use it and which installed models it runs on. Files that
Autodetect imported show where they came from, as the download's site only,
never a link. Files kept in Autodetect show why they stay.

- Opening the page scans by itself when model folders changed or RF was restarted
  since the last scan. **Scan again** reads the folders at any time. A scan only reads; it never moves anything. Stop keeps the
  last finished scan. The result is stored in the cache folder as
  `model-library.json`.
- **Statuses:** Ready; Shared (more than one model loads it by name); Missing
  parts (a model's template needs a file that isn't installed); Duplicate
  (same SHA-256 as another file); Needs a base model (no installed
  model of that family); Unsupported (Autodetect can't place it, or it is made
  for a family RF has no workflow for, such as SD 1.5); Needs review.
- **Missing parts** names a compatible file that is already installed, when
  there is one. Choosing it in the model's Components skips the download;
  RF never swaps it in on its own. Download missing parts queues the rest.
- **Remove selected** first lists the files with their sizes. It refuses files
  another model needs, changed since the scan, still downloading, or outside
  the model folders. **Delete now** frees the space at once and cannot be
  undone. **Set aside** moves them to `model-quarantine/<time>/` in the app
  folder: **Restore** puts them back (never over a file that took their
  place), and they take up their space until you press **Delete** under
  Files set aside. The preview, info and trigger words beside a model go with it,
  and Restore brings them back.
- To test: drop a small LoRA into `models/images/loras` while RF runs, press
  Scan again, select it, **Remove selected**, **Set aside**, then **Restore**. The
  file must come back byte-for-byte and the batch folder must disappear.

## Profiles and priority

**Settings → Profiles & Storage → Model & output folders** changes the folders; see
[Choosing folders](paths.md). A folder for one media is saved under its own key,
`path_checkpoints_images` or `path_loras_video`, as a list with the folder for new files first; without the key the
app's own folder is used. A blank `path_diffusion_models` list
disables those additional browser roots.

`paths.json` retains existing settings keys and custom values. Newly created
profiles use `path_clip: "../models/text_encoders/"`,
`path_diffusion_models: ["../models/diffusion_models/"]` and
`path_embeddings: ["../models/embeddings/"]`. Profiles already pointing at
`../models/clip/` continue to prefer that folder. Either standard local location
also searches its counterpart. The same alias rule applies to standard
`diffusion_models`/`unet`, `embeddings`/`embedding`, and `controlnet`/`t2i_adapter`
folders. Explicit custom roots remain authoritative and do not gain an unexpected
local fallback. Folder discovery itself never creates alias folders or downloads.
New downloads targeting one of these standard local aliases use its canonical
counterpart. Existing files in either folder retain their configured lookup
priority. Startup prepares canonical destinations rather than recreating missing
local alias directories. Custom destinations are unchanged.
`path_clip` accepts one folder or a list; saved single-string roots remain
readable and retain their order when saved as a list. Existing scalar cache and
download fallbacks use the first root while file lookup searches all of them.

The image browser searches configured checkpoint roots before diffusion-model
roots, in their configured order. Duplicate relative filenames appear once and
resolve to the first matching root; use distinct names when keeping variants.
Component inventory, catalog lookups and native folder registration use the same
ordered roots. Existing native backend defaults remain registered after profile
roots, including their native supported-extension rules.

The native capability ledger separately records all 27 pinned native folder roles
and five GGUF aliases, with native reader and RF root category. A registered bucket
does not imply an RF acquisition/UI consumer. GLIGEN, hypernetworks, classifiers,
detection and advanced codec/patch roles retain named implementation or consumer
review work; audio, video, training and arbitrary custom-node roots retain scoped
exclusions. See native coverage.

The default data root is the checkout; `RF_DATA_DIR` selects another writable root.
Legacy relative values still resolve from the former `modules/` base, so
`../models/text_encoders/` resolves to `<data root>/models/text_encoders/`.
See [Settings](settings.md) for profile persistence and restart behavior.

## Consolidating an existing installation

Startup creates missing canonical folders without recreating
legacy aliases. Existing
`clip`, `unet`, `embedding` and `t2i_adapter` folders still work and need not be
renamed for compatibility. To consolidate them explicitly, move their contents
to `text_encoders`, `diffusion_models`, `embeddings` and `controlnet`, respectively.
Preserve relative subdirectories and companion files. Check every destination
first and stop on a collision; never overwrite a model with the same name.
Record sizes and hashes before moving and verify them afterward. Remove the old
directory only when empty. Update standard local profile paths to their canonical
counterparts if desired; retain custom paths and their order.

Checkpoint subdirectories can contain model weights, download metadata, range
manifests or user organization. Their names alone do not establish that they are
obsolete. Keep unknown files, partial downloads and cache metadata until their
ownership and purpose are established. A diffusion-only weight can remain under
`checkpoints`, since both model categories share the image browser.

## Support boundary

File placement cannot make an unsupported architecture compatible. Use **Images →
Models → Components** to see the selected image model's
encoders and VAE and to download missing ones. A diffusion-only
file is detected by the native loader and reuses its detected model while loading
missing external components; it is not treated as a complete checkpoint merely
because it appears in that browser.

The model list shows installed files. Search, selection, details and Refresh
use local files and cached metadata; they download nothing. Place more
supported weights in a configured folder and use **Refresh** on the Models page to see them.

### Components of a checkpoint

**Images → Models → Components** lists the encoders and VAE the selected model uses, with their sizes and status. The
same list is under **Components** in a checkpoint's details in **Models → Installed**.

- A part built into the checkpoint is used from there and cannot be changed.
- **Automatic (default)** uses the workflow's own file when it is installed, else one RF finds. Choose another installed
  file to use that instead. Files that do not fit are left out; one marked **untested** could not be checked.
- A choice is saved at once, for this checkpoint only, and applies the next time the model loads. No restart is needed.
  It is tied to the checkpoint's path, size and time, so a replaced file starts again with Automatic.
- **Download missing** fetches the parts you do not have. It is not available offline.

A queued image keeps the choices it was started with. Legacy pickle checkpoints cannot be inspected without loading
them, so they use the profile-wide choice (`settings.json`) and show no list. Which files fit is read from their
safetensors headers: a planar 16-channel VAE does not replace the Qwen Image/Anima or Wan 2.1 one, Wan 2.2 and Qwen
Image 2.1 have their own, and Qwen Layered uses `vae_qwen_image_layered` (RGBA). A header that fits does not guarantee
picture quality.

### Checkpoint tools

Select a checkpoint in **Models → Installed**. **Inspect & check weights** reads the file and reports its size, tensor
types and damage. **Create optimized / quantized copy** writes a smaller copy beside the original: **FP16**, **BF16**,
**INT8** or **FP8**. The original is never changed and an existing copy is never overwritten. FP16 refuses values that would overflow
and keeps tensors that are not FP32. A copy runs to completion once started, and appears in the list
when it is done. INT8 and FP8 are switched off, with the reason, when the file cannot be quantized.

**INT8** writes `<name>.int8.safetensors` beside a transformer image
checkpoint (Anima, Flux, Qwen and similar). The large attention and MLP linear
weights inside the transformer blocks are quantized with the installed kernel
library to INT8 with a per-row scale and a ConvRot rotation, and each gets the
per-layer `comfy_quant` record and `weight_scale` the pinned native loader
reads; embedders, modulation, output layers, biases and bundled encoders are
copied unchanged. The runtime has dedicated INT8 linear kernels for AMD (HIP)
and NVIDIA devices, so the copy runs natively rather than being converted back.
The conversion runs on the CPU and leaves the GPU to the image worker; Anima
(3988 MB) took about 85 seconds and produced a 2216 MB file. UNet checkpoints
(SDXL) and files that are already quantized are refused with the reason.

Quantization changes the numbers: the same seed gives a different image. To
decide whether to keep a copy, generate with the original and the copy at the same seed. On an RX 7900 XTX with
ROCm 10.2 (one prompt each), the
Anima INT8 copy is about 7% faster at 1024 and 1536 px; the JANIMA copy (3081 MB
instead of 5572 MB) is about 6% faster at 1024 px, uses 8.9 GB of GPU memory
instead of 11.2 GB and gives almost the same picture.

## LoRAs and embeddings

**Images → Models → LoRAs** and **Embeddings** list the installed files. Click a LoRA to use it, set its **Strength**, and
click it again or **Remove** to stop. **Only LoRAs that fit this model** hides the others; **Not checked** marks a file
whose layers could not be read. Several can be active, each with its own strength.

Trigger words are
buttons that add them to the prompt; **Add trigger words and character looks when
generating** adds them by itself. Known triggers come from local metadata or the existing text
sidecar cache; an unknown trigger is not guessed from the filename.

Each embedding has its own **Automatic / Positive / Negative** target.
Automatic recognizes established negative embeddings or a description
recommending only the negative prompt; otherwise it uses Positive. A local JSON
sidecar can supply `prompt_target: "Positive"` or `"Negative"`. **Activate** adds the embedding, or moves one you
added with it to a newly chosen target; **Remove** takes it out. References you typed or edited stay as they are.
Embedding triggers use verified metadata or an unambiguous installed file stem;
`embedding:filename` works too. Manual weighted references such as
`(embedding:detail:0.8)` retain their native encoder behavior.

The pinned backend also defines `configs`, `gligen`, `hypernetworks`, `detection` and
other native node categories. A folder alone does not add an application workflow.
Existing `clip_vision`, `latent_upscale_models`, `latent_upscalers`, `faceswap` and
`vision` folders are retained; their presence is not a new support claim. Local
`style_models` and `photomaker` files have explicit image-prompt adapter consumers. No
video model support is added or qualified by this layout.

## Card pictures

A card picture comes from the first source that has one:

1. the installed model's own local preview;
2. an image file in the pinned Hugging Face repository (RF reads its file list
   and one image, nothing else), or the Civitai listing's picture;
3. for an image model, the thumbnail of the official ComfyUI template that loads that
   exact model file, else of its class's text-to-image template; the templates ship
   with ComfyUI, so this works offline and for gated repositories;
4. an icon for the kind of model.

A repository renamed by its publisher is accepted when the pinned revision
matches. A gated repository (401/403) counts as having no artwork and is not
asked again. Pictures above the decode limit are read at reduced size.

Card pictures in the served cache folders (`catalogue-previews`,
`default-previews`, `card-previews`, ComfyUI template media directories, and
the checkpoint, LoRA and embedding caches) are served through
`/api/v1/media/file` with allowlist root validation, without duplicating each picture
on every update. The model and LoRA cards in Images work the same way.

A page of cards reads `model_paths` once (each read re-checks that the cache and outputs
folders exist and costs about 20 ms).

## Civitai

**Models → Download → Civitai** (Images and Video) lists what Civitai offers now, by type (Checkpoint, LoRA, Embedding
and others), sorted by most downloaded, highest rated or newest, for a chosen period. **For {model}** keeps what fits one
of your model families.

Only entries the application can run are kept: the base model named by the
listing must be a supported family, the
file must be `.safetensors` or `.gguf`, and the publisher must state its SHA256.
Models the site marks as mature are left out, and mature previews of installed models are blurred, unless you tick
**Mature** (the same switch as **Settings → Appearance & Language → Show mature content**; off at first, remembered). Those it sells or keeps in early access
are left out unless you tick **Paid**. In the list, pictures the site rates for everyone come first.

A list is saved in `cache/popular/popular-models` and its pictures in
`cache/popular/catalogue-previews/popular`. It is fetched again when it is older than
six hours or when you press **Refresh**, and stays if the site cannot be reached. Offline mode
shows the saved list only. Requests contain the chosen category, sort order and
period, nothing about this installation.

**Download** verifies the listed SHA256 before the file appears in its folder.
Some files are given only to signed-in accounts: add your key under **Settings → Connections & Keys → Civitai API
key**. **Info** opens the model's page.

### ComfyUI templates

**Recommended** reads the template data installed with ComfyUI
(`comfyui-workflow-templates`), so it works offline and needs no cache:
`features/models/comfy_template_catalogue.py` takes title, description, model
families, use count, date, total size and thumbnail from the template index, and
the files from each loader node's `models` property (name, Hugging Face URL,
ComfyUI folder). A template is listed when it is open source and every file is a
Hugging Face file in a folder RF has; the folders map as `text_encoders` → text
encoders, `upscale_models` → upscalers, and so on.

Select a card to see its files and which are installed.
**Download** fetches only the missing files. Right before each
file, its current commit, size and SHA256 are read from Hugging Face (with the
`hf auth login` token for gated repositories) and the download is pinned and
verified against them. A file Hugging Face gives no SHA256 for is refused.

A new ComfyUI template release appears here on the next start with no change in RF.
