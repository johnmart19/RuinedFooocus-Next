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
- **Custom folders** set under Settings → Paths keep their priority and get the
  same media folders inside them: a LoRA folder `E:/Loras` becomes `E:/Loras/video`,
  `E:/Loras/images` and so on, and downloads go there when it comes first.
- **Sorting is automatic.** A few seconds after start, and then every minute while
  no job runs, files in the old flat folders (`models/loras` and so on) and in
  custom folders move to their media folders; old folders left empty are removed.
  Turn this off under **Settings → Profiles & Storage → Sort models into media
  folders automatically**, for example when another program uses the same custom
  folders. **Models → Sort into media folders** shows the same moves and runs them
  at once. Moves on the same drive copy nothing; a file in use stays where it is
  and keeps working; an existing file of the same name is never overwritten.
- **Long paths on Windows.** Without Windows' long paths setting, a path over 259
  characters can't be opened. A move whose new path would be too long is skipped
  and reported; a download then goes to a shorter folder of the same type, or
  explains how to turn long paths on (Settings → System → For developers).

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
split formats (safetensors shards without an index) stay in `autodetect`.
To test: drop a two-part GGUF; nothing moves until both parts are complete, then
both arrive in `models/chat/llm` together and Chat lists the model once.

Startup and **Settings → Maintenance → Recheck folders** recreate missing default
image and Chat model directories. **Refresh files** and actual model scans also
recover owned categories after deletion while the app is open; refreshing clears
a selected checkpoint that is not installed. Recovery creates empty folders,
not deleted weights. Existing weights are never moved or replaced.

Missing custom model locations remain unavailable until their drive or folder is
restored. Downloads reject a missing custom root, including one removed after a
request was queued. Automatic recovery rejects links/reparse points in owned
folders and reports permission errors; it never recreates an absent data-root mount.
Legacy aliases remain searchable without being recreated. Chat retrieval encoders
use the separate `models/rag_embeddings` directory, not image textual inversions.

`geometry_estimation` holds Depth Anything 3 and the Lotus depth checkpoint that
ControlNet depth preprocessing can use (with a compatible SD VAE). The `detection`
folder holds the MediaPipe face landmarker bundle for still facial overlays.
RT-DETR/SAM retain their existing checkpoint/diffusion utility roots. ComfyUI's
own depth, normal, pose and albedo workflows keep their files in ComfyUI's folders. See
still geometry utilities.

Any other model folder ComfyUI defines (for example `frame_interpolation`, and the
ones later ComfyUI releases add) is `models/<name>`: RF registers it with ComfyUI
and downloads template files there, without a setting of its own.

`audio_cpp` holds audio.cpp's model packages (**Models → audio.cpp**), each in the
folder its audio.cpp spec names.

`model_patches` holds the patches ComfyUI templates load (Anima LLLite, Z-Image Fun,
Qwen DiffSynth) and Qwen Image 2.1 Union.

Local GLIGEN weights use `models/gligen`; native nested Torch hypernetworks use
`models/hypernetworks`. Their ordered custom roots are configured under Settings
→ Profiles & storage → Paths. Discovery is explicit from **Native layout and
attention** in Create; see its compatibility and replay guide.

The image loader uses the pinned ComfyUI backend. The default layout follows
its canonical `text_encoders`, `diffusion_models` and `embeddings` names while
continuing to find files in the old locations. Files already in model folders
stay where they are. Use the folders below or drop files into `models/autodetect`.
Startup and **Recheck folders** create missing canonical model directories. Source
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
| `loras`                | Adapters selected in Create, including typed GGUF LoRAs, applied through native image-model and text-encoder loaders.                                                    |
| `embeddings`           | Textual-inversion embeddings used through `embedding:filename` with a compatible text encoder.                                                                           |
| `controlnet`           | Models used by the existing canny, depth, recolour and sketch guidance workflows.                                                                                        |
| `model_patches`        | Compatible safetensors patches for Qwen Image 2.1 Fun ControlNet Union.                                                                                                  |
| `geometry_estimation`  | Depth Anything 3 small/base weights for automatic depth preprocessing.                                                                                                   |
| `background_removal`   | Compatible BiRefNet `.safetensors` or `.sft` weights for [Create → Image tools → RemBG](integrations/gpu-background-removal.md).                                         |
| `upscale_models`       | Image upscalers used by existing image upscaling controls.                                                                                                               |
| `vae_approx`           | Native approximate preview decoders and explicit full encoder/decoder pairs; see the paired codec guide.                                                                 |
| `llm`                  | Local Chat and optional prompt-rewrite GGUF weights, handled by the separate llama.cpp runtime.                                                                          |
| `autodetect`           | Drop any model file here; it moves to its media and type folder. See [Autodetect](#autodetect).                                                                          |

Models Refresh offers its validated index and keeps its eight shards together.

## Models and downloads

****Models**** is the shared acquisition view. **Create →
Models → Browse model catalogue** opens it without changing your prompt or selected
checkpoint. **Discover** lists registered catalogue artifacts, including installed
ones. **On device** lists installed files and custom local imports. Search and
the category, workflow and quantization filters use the current filesystem snapshot.
The selected file and its details stay open when a view or filter hides its card.
In **Create → Models**, the selected publisher name and version also stay above
checkpoint search. Card names omit technical identity suffixes; exact filenames
remain in details. Installed image diffusion files, including registered Qwen
Image 2.1 safetensors and GGUF variants, use their native family identity for
activation. The Image models category excludes declared video-only entries.
**Refresh local catalogue** rescans the configured roots without loading weights
or moving model files. Local sidecars and cached artwork appear immediately.
Bounded background requests can then add published artwork for an exact pinned
catalogue source; offline mode keeps the local/cache view and placeholders.

Cards use existing local sidecars and cached previews. When two variants share a
stem, an exact sidecar such as `model.gguf.preview.png` identifies the variant's
image. Select a card for its exact file, source, license, published/local size,
registered companions and recorded memory estimates for each available context.
Missing evidence stays unknown. Available weights are separate from
a callable workflow; video-only resources and bundle manifests cannot be downloaded
from this view. A same-name file with a different published size remains visible
as a conflict and cannot be replaced or activated by the catalogue.

The primary action follows the selected file: **Download selected files** for a
missing artifact, **Resume download** for a matching saved HTTP partial, or **Use**
for an installed compatible resource. Cancel belongs to the running download;
another installed model remains usable while that download continues. Missing
companions have a separate secondary action when the checkpoint is already
installed. Each download captures the current source tuples and destinations.
The optional companion set uses registered dependencies; additional workflow
dependencies without registered identities remain described in the details.
Download options include a free-space reserve (100 GiB by default) and an explicit
choice for unknown-size downloads. Published file size is not a model's RAM/VRAM
requirement. No device-fit claim is inferred from quantization or file size.

Preparation uses the same bounded service as image and Chat requests. Progress
belongs to the captured job even while you browse another card. **Cancel this
download** cancels this session's subscriptions, retaining installed files and
other sessions' subscribers. A failed file cancels only this session's remaining
subscriptions. Completion, partial failure and cancellation refresh local presence;
none changes the active model. Explicit **Use installed checkpoint in Create**
revalidates the local file and selects only the checkpoint control. Prompts and
other deliberate generation choices follow the existing model-selection contract.
Filtering keeps the selected file's details and action available even when its
card no longer matches. Use still checks the current selection and local file.
Selecting a custom image card inspects its native header through the existing
model index. Recognized supported image families can then be selected in Create;
unknown or changed files remain unqualified. Card selection publishes its details
and action availability together, without relying on a hidden-state event.

An installed text encoder or VAE can offer **Use for selected checkpoint** when
its native reader, tokenizer/layout and current companion set match an external
role on that checkpoint. This changes the session choice without downloading
the file again or saving a profile. The component inventory refreshes to show
the effective file; **Save this component choice** remains the explicit
persistent action. Bundled roles stay fixed, and unverified files remain
available through the advanced component editor.

Installed Chat weights offer **Select installed file in Chat**. This selects the
exact local family/file and opens Chat; **Load** remains explicit. The current
loaded runtime and conversation draft stay intact. Image-tool resources without
an atomic caller handoff remain visible with their compatibility details and do
not advertise an unsupported Use action.
Supported installed image tools open **Create → Image tools** with the exact
resource selected. This selects that tab's own group, independently of the
Generation/Models group. Library Edit, Inpaint and Remove background use the
same destination; Upscale opens Generation.

A failed or cancelled transfer can be retried. An ordinary HTTP partial offers
Resume only after its saved source, digest and size receipt matches; the server
must still permit resuming. SDK partial cache is shown as unverified until that
transport checks it. Size conflicts remain errors rather than replacement
downloads. Artwork arriving in the background updates matching images only,
preserving the selected file, search, page, focus and scroll.

After a checksum-verified download, current native image source details can be
cached directly from the preparation service's completion identity. This avoids
rehashing the same large file when its source-specific defaults are selected.
Changed files invalidate that proof. A cache write failure retains the installed
file and explains the explicit Inspect route. Source identity does not qualify
device fit or image quality. See prepared source metadata.

Catalogue transfers remain disabled offline; installed files, evidence and local
selection are still available. The guest interface does not construct owner Settings
or these acquisition endpoints. Disk reserve and companion choices are session
options, not hidden changes to the user's saved profile.

### Actual folder consumers

The catalogue uses `PathManager.get_model_folders`; it introduces no new folder
authority. Existing canonical/legacy root ordering, custom roots and collisions
remain governed by `core/model_folders.py` and the local model index.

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

Image tools lists installed ControlNet and T2I adapter files from the ordered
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

## Inbox sorting

Autodetect (above) is this sorter. Drop finished files into `models/autodetect`,
or use the folder configured under Settings. Sorting starts with the app and normally notices a new file
within two scans, about ten seconds before any file or network processing.
The sorter uses exact catalogue checksums and recognized model headers.
With online model metadata enabled, it can also ask Civitai about an
unidentified file by SHA-256. Local identification works offline.

Recognized files and their matching previews, captions and metadata move
together. The sorter uses the first configured folder for the category and
keeps the filename. It keeps subfolders for categories that scan them. Refresh
an open model picker to see newly sorted files. An
occupied destination, incomplete file or uncertain category leaves the file
in the inbox. Place split weights and complete Diffusers bundles in their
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
- **Cleanup** is a preview first. It refuses files that are in use, changed
  since the scan, still downloading, or outside the model folders. Moving
  puts files in `model-quarantine/<time>/` in the app folder with a
  `manifest.json`, not in the recycle bin. Restore puts them back, and never
  over a file that took their place. Disk space is freed only when you empty
  that folder yourself.
- To test: drop a small LoRA into `models/images/loras` while RF runs, press
  Scan again, select it, Review cleanup, move it, then Restore. The file
  must come back byte-for-byte and the batch folder must disappear.

## Profiles and priority

**Settings → Profiles & Storage → Paths** exposes Checkpoint folders, Diffusion
model folders, Text encoder folders, LoRA folders, Embedding folders and the other
existing storage controls. Save and restart to apply path changes to model
discovery and the initialized backend. A blank Diffusion model folders list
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
Text encoder folders accepts one root per line; saved single-string roots remain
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

Startup and **Recheck folders** create missing canonical folders without recreating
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

File placement cannot make an unsupported architecture compatible. Use **Models →
Model → Image model components** to inspect the selected image model's expected
encoders/VAE and explicitly download missing catalog components. A diffusion-only
file is detected by the native loader and reuses its detected model while loading
missing external components; it is not treated as a complete checkpoint merely
because it appears in that browser.

The model browser selects installed files. Search, selection, details and Refresh
use local files and cached metadata; they do not acquire a default checkpoint.
Clicking the already selected model leaves it selected without repeating its
selection callbacks. Place additional supported weights in a configured root
and use **Refresh All Files** to rescan.

The component table shows only the selected image model's detected encoder and VAE
roles. **Built into checkpoint** means Automatic uses the native bundled component; an
external profile override is ignored for that bundled slot and is not counted as a used
file. Existing saved overrides remain available to models that need external components.
**Component choices for this checkpoint** edits one of the displayed roles. Automatic
resets only that checkpoint/role: the workflow's own file when installed, else RF's automatic choice. Legacy profile-wide choices remain
inherited by untouched roles. Saved choices are tied to the checkpoint's canonical path,
size and timestamps, so replacing a file starts a fresh scope; two different checkpoints
retain independent choices. Choices apply at the next model load, without an application
restart. For inspectable safetensors and image GGUF checkpoints, a queued image request,
API request and saved image setup capture their own choices; subsequent edits cannot
change an already queued request. Legacy pickle checkpoints keep their existing
profile-wide fallback behavior; their bundles cannot be inspected safely without loading
weights, so the contextual editor and complete component snapshots are unavailable for
them. Installed alternatives use cached safetensors headers and the initialized native
text-encoder classifier. Known incompatible architectures are excluded from new
alternatives. Unverified alternatives appear only with the explicit advanced option;
header compatibility does not certify output quality. No model weights are loaded when
browsing. Built-in text encoders stay locked to the native bundle; VAE roles can offer
the compatible full approximate pair explicitly. Qwen Image/Anima and Wan2.1 VAE
alternatives require the native RGB, 16-latent, eightfold spatial layout, including its
temporal resampling signatures. A planar 16-channel VAE is not interchangeable. Wan2.2
and Qwen Image2.1 have distinct layouts and are excluded from that role; other
unrecognized formats remain unverified and require the advanced option. Identified Qwen
Layered sources instead select their own `vae_qwen_image_layered` RGBA role (16 latent
channels, 8× scale). The native loader verifies four output channels before sampling. An
existing missing, incompatible or unverified choice remains displayed with its status
until you explicitly replace it or save Automatic. Saving commits the profile before
publishing new active settings; a failed save preserves the previous settings and
selection. Missing catalogue companions have a separate **Download missing** action,
disabled offline. Its byte progress uses the shared preparation service; an unknown
total stays indeterminate. **Cancel component download** cancels this session's
subscription, preserving other sessions' transfers and installed files. Transfers have
bounded retries and report completion, cancellation or failure. Presence alone does not
certify architecture compatibility or integrity.

**Checkpoint tools** applies to the current image model. Inspect reads its local
safetensors header and checks whether FP16 conversion is useful; **Check weights** and **Create FP16 copy** are explicit disk
jobs. FP16 conversion preserves the source and non-FP32 tensors, refuses invalid
or overflowing values and never overwrites an existing result. The action is
disabled when the header predicts less than one percent saving, including wholly
BF16/FP8 files. These disk jobs currently run to completion once started. Selecting
another checkpoint updates its header details while a disk job runs. A completed
job for the previous selection cannot replace the current report or action
availability. A completed FP16 copy is retained; refresh files to list it if the
selection changed before its result arrived.

**Create INT8 copy** writes `<name>.int8.safetensors` beside a transformer image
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
decide whether to keep a copy, **Benchmark pair** generates twice at
1024 × 1024 with the original and with its copy and reports the second run of
each in seconds and the GPU memory in use with each; both images are saved for
a quality comparison. On an RX 7900 XTX with ROCm 10.2 (one prompt each), the
Anima INT8 copy is about 7% faster at 1024 and 1536 px; the JANIMA copy (3081 MB
instead of 5572 MB) is about 6% faster at 1024 px, uses 8.9 GB of GPU memory
instead of 11.2 GB and gives almost the same picture.

## LoRAs and embeddings

Search the combined resource cards by name or metadata, or filter by type. Select
a card to see its identity and known triggers, then use **Activate** or double-click
or drag it into Selected. **Remove** deactivates the selected LoRA or undoes an
unchanged embedding insertion made by the cards in this session. Manually written,
replayed or subsequently edited embedding references remain editable in the prompt;
the cards never relocate them. Repeated activation is idempotent. Multiple active
resources retain their own weights and prompt destinations.

LoRA weight appears only for a selected LoRA. Displaying its trigger words does
not insert them into the prompt; **Append LoRA trigger words to the prompt** remains
an explicit option. Known triggers come from local metadata or the existing text
sidecar cache. An absent LoRA trigger is shown as unknown rather than inferred
from its filename. Active resources show attributed triggers and their targets.

Each selected embedding has its own **Automatic / Positive / Negative** destination.
Automatic recognizes established negative embedding identities or a description
recommending only the negative prompt; otherwise it uses Positive. A local JSON
sidecar can supply `prompt_target: "Positive"` or `"Negative"`. An explicit per-item
choice overrides Automatic for future activations without moving existing words.
Embedding triggers use verified metadata or an unambiguous installed file stem;
`embedding:filename` remains supported. Manual weighted references such as
`(embedding:detail:0.8)` retain their native encoder behavior. Refresh rescans local
resources without loading weights or downloading files. Configure roots in
**Settings → Profiles & Storage → Paths**.

The pinned backend also defines `configs`, `gligen`, `hypernetworks`, `detection` and
other native node categories. A folder alone does not add an application workflow.
Existing `clip_vision`, `latent_upscale_models`, `latent_upscalers`, `faceswap` and
`vision` folders are retained; their presence is not a new support claim. Local
`style_models` and `photomaker` files have explicit image-prompt adapter consumers. No
video model support is added or qualified by this layout.

## Download catalogue order and pictures

The catalogue lists image models first, then LoRAs, embeddings, ControlNet and
other add-ons, then upscalers and supporting components, and Chat models last.
Inside a category the catalogue's own order is kept.

A card picture comes from the first source that has one:

1. the installed model's own local preview;
2. an image file in the pinned Hugging Face repository (RF reads its file list
   and one image, nothing else), or the Civitai listing's picture;
3. for an image model, the thumbnail of the official ComfyUI template that loads that
   exact model file, else of its class's text-to-image template; the templates ship
   with ComfyUI, so this works offline and for gated repositories;
4. the category artwork, dimmed, captioned with the model family, the upscale
   factor or the category.

A repository renamed by its publisher is accepted when the pinned revision
matches. A gated repository (401/403) counts as having no artwork and is not
asked again. Pictures above the decode limit are read at reduced size.

Card pictures in the served cache folders (`catalogue-previews`,
`default-previews`, `card-previews`, ComfyUI template media directories, and
the checkpoint, LoRA and embedding caches) are served through
`/api/v1/media/file` with allowlist root validation, without duplicating each picture
on every update. Create's model and LoRA cards work the same way.

A page of cards reads `model_paths` once (each read re-checks that the cache and outputs
folders exist and costs about 20 ms). With 36 cards a page turns in about 1.1–1.4 s; the
first catalogue read after start takes 2–15 s depending on the disk cache.

## Popular now

**Models → Popular now** lists what is downloaded most at the moment, so the
choice does not depend on the reviewed catalogue being edited. It has three
sources:

- **Civitai** for image models and LoRAs, sorted by most downloaded, highest
  rated or newest, for the last week, the last month or all time.
- **Hugging Face** for GGUF chat models, sorted by trending, downloads or likes.
- **ComfyUI** for the official image and image-tool templates, sorted by use in
  ComfyUI, date or name.

Only entries the application can run are kept: the base model named by the
listing must be a supported family (the same table the model loader uses), the
file must be `.safetensors` or `.gguf`, and the publisher must state its SHA256.
A base model the application does not know is left out rather than guessed.
Models the site marks as mature are left out unless you tick the box; either
way only pictures the site rates for everyone are shown, and an entry without
one keeps the captioned category artwork.

A list is saved in `cache/popular/popular-models` and its pictures in
`cache/popular/catalogue-previews/popular`. It is fetched again when it is older than
six hours or when you press **Refresh now**; a saved list is shown at once
while the new one loads, and stays if the site cannot be reached. Offline mode
shows the saved list only. Requests contain the chosen category, sort order and
period, nothing about this installation.

**Download** saves the file into the first checkpoint, LoRA or chat model
folder and verifies the listed SHA256 before the file appears there. For a chat
repository the file is chosen at that moment: one GGUF in a common 4–8 bit
quantization (Q4_K_M first) of at most 24 GB, never a split or projector file.
Some Civitai files are given only to signed-in accounts; the application does
not sign in, says so, and links the model page.

### ComfyUI templates

The **ComfyUI** source reads the template data installed with ComfyUI
(`comfyui-workflow-templates`), so it works offline and needs no cache:
`features/models/comfy_template_catalogue.py` takes title, description, model
families, use count, date, total size and thumbnail from the template index, and
the files from each loader node's `models` property (name, Hugging Face URL,
ComfyUI folder). A template is listed when it is open source and every file is a
Hugging Face file in a folder RF has; the folders map as `text_encoders` → text
encoders, `upscale_models` → upscalers, and so on.

Selecting a template lists its files, their folders and which are installed.
**Download** fetches only the missing files, one after another. Right before each
file, its current commit, size and SHA256 are read from Hugging Face (with the
`hf auth login` token for gated repositories) and the download is pinned and
verified against them. A file Hugging Face gives no SHA256 for is refused.

A new ComfyUI template release appears here on the next start with no change in RF.
