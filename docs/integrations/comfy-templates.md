# ComfyUI templates engine

RF runs the official ComfyUI workflow templates (package `comfyui-workflow-templates`,
installed with ComfyUI) through ComfyUI's own executor. A model or feature that ships
with an official template works in RF without model-specific code; RF adds only what
a template cannot express.

The package splits its data into bundles: `comfyui_workflow_templates_json` holds the
template JSON and `index.json`, which RF reads directly; thumbnails, audio samples and
input media sit in the media bundles and are found through the package's manifest API
(`comfyui_workflow_templates_core.get_template_entry` / `get_asset_path` /
`iter_assets`, in `backends/comfy/template_package.py`), never by the bundles' folder
layout.

## What is implemented

| Part      | Module                                 | Behaviour                                                                                                                                                                                                             |
| --------- | -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Converter | `backends/comfy/workflow_templates.py` | Saved (UI) workflow → executable prompt: inlines subgraphs (inputs matched by name), maps widget values with each node's schema (V3 dynamic combos, seed control entries), drops notes, reroutes and comparison nodes |
| Controls  | `Workflow.controls`                    | The top-level subgraph's inputs (for example `text`, `text_1`, `seed`, `width`, `unet_name`), each resolved to the node widget it sets                                                                                |
| Binding   | `bind(workflow, values)`               | Applies RF values to controls, then `prune` resolves switches with a constant choice and drops branches no output reaches                                                                                             |
| Runner    | `backends/comfy/workflow_runner.py`    | `run(prompt, outputs, progress=, check_cancelled=)` validates with `execution.validate_prompt`, executes with one shared `PromptExecutor` (node cache kept between runs) and returns the written image files          |

Model files resolve through ComfyUI's folder lists, which RF fills with its model roots
(`backends/comfy/model_paths.py`), so a template finds RF's files by name.

## Create through templates

`features/generation/comfy_templates.py` runs every Create generation through a ComfyUI
workflow template.

1. The template is chosen by ComfyUI's own model class, never by RF family names:
   the template that ships the selected file, else the most used Text to Image
   template whose model file has the same ComfyUI class (`SDXL`, `Anima`,
   `Ideogram46`, ...). When one class covers several models with different text
   encoders (`Flux2`: dev with Mistral 24B, Klein 4B and 9B with Qwen3 4B and 8B),
   `closest_variant` first keeps the templates whose own file is the same variant: a
   different size word (`4b`, `9b`) rules a template out, then the most shared name
   words (`klein`, `base`, `dev`) win; a file name that says nothing keeps them all.
   The Models page's component list uses the same template. A model whose class has
   no template is not supported.
   The selected file's class comes from ComfyUI's detector on its tensor header.
   Each template's class comes from `resources/comfy_template_classes.json`
   (`backends/comfy/template_classes.py`): the header of the file in the template's
   main model loader, read from Hugging Face with two range requests and classified
   by the same detector.
2. RF fills the template's controls: positive and negative prompt (found by tracing
   which input each encoder feeds), seed, size, steps, CFG, sampler, scheduler and the
   model file. Prompt weights `(text:1.5)` stay for encoders that parse them (CLIP,
   T5, Anima, Wan, LTX); for encoders that read them as text (Qwen-Image, Z-Image,
   Krea 2, Flux 2 and 3, Ideogram, MiniMax, Hunyuan Video 1.5, Kandinsky 5 ...) the
   weights and `\(` escapes are removed and plain parentheses stay
   (`backends/comfy/text_weights.py`, `[Prompt]` console line). ComfyUI is asked,
   not a list: the class's tokenizer is built and "a (cat:1.5)" compared with
   "a cat" (extra tokens in any encoder stream mean literal); a tokenizer that
   needs the model's own files is read from source instead (only
   `sd1_clip.SDTokenizer` parses weights, `disable_weights=True` turns that off).
   The selected file replaces the template's model only when that model is
   the class's base (what its text-to-image templates load); a template built on a
   dedicated variant (an edit or fill model) keeps it (`own_model`). The template keeps
   its own text encoder and VAE when installed; a built-in component replaces them, a
   chosen one replaces either, and RF's automatic choice only stands in for a missing file.
3. Active LoRAs are inserted as `LoraLoaderModelOnly` nodes after the model loader.
4. Progress, previews, cancel and the saved image go through the normal worker. The
   image metadata records `image_engine: comfy-template` and `comfy_template`.

### Edits through edit templates

A native image edit (**Images → From image** with a source image and an edit model, the Editor's prompt
edits, or `/v1/images/edits`) without a mask or guide hand-off runs the model's
official edit template: among the templates of the file's ComfyUI class tagged Image
Edit, the one taking the most of the supplied images (source first, then references),
then the most used. `staged_sources` writes the images into ComfyUI's input folder for
the template's `LoadImage` nodes in graph order and removes them afterwards. Edits keep
the size the template derives from the source; RF's width and height are not applied.
Guided edits are not supported by templates. RF provides `PromptServer.instance` (its
executor stand-in) because some nodes report progress text through it.

### Inpaint, outpaint and image to image

Masked edits and canvas extension (Create's Inpaint, the Editor's inpaint and
outpaint, `/v1/images/edits` with a mask or `borders`) run the official inpaint
template of the file's ComfyUI class: a template tagged Inpainting that loads one
image (for example Anima's LLLite inpainting, Qwen Image InstantX inpainting). `_use_inpaint` binds the
staged source to its `LoadImage` and replaces the template's mask (the `LoadImage`
alpha output or its `Painter` node) with RF's painted mask, grown by Mask expansion,
or with `ImagePadForOutpaint`'s padding mask. The unpainted pixels are copied back
with `ImageCompositeMasked` through a mask blurred by 16 px, so the seam is soft.
The Editor's **ComfyUI workflow** action runs any inpainting template directly; its
mask handling is described in [ComfyUI-native design](../comfyui-native-design.md#tasks).

Image to image (**Images → From image → Img2Img**) runs the model's own text-to-image template:
`_use_source` VAE-encodes the source with the template's VAE in place of its empty
latent and sets the template's denoise (KSampler or scheduler `denoise`, or a
`SplitSigmasDenoise` on custom samplers' sigmas). Masks are refused there: models not
trained for inpainting ignore the surrounding image when they repaint a masked area.
Sources are resized to a multiple of 16 pixels and Create's size becomes the source
size (plus the outpaint margins).

### ControlNet

**Images → From image** → Canny, Sketch, Recolour, Control (a chosen control model) and Depth
first look for the model class's own control template (`control_template_for`):
a template tagged ControlNet that edge-detects its single input with ComfyUI's
`Canny` node, or for Depth a depth-control template that estimates depth itself
(for example Anima's LLLite any-control and depth templates, Z-Image's and Qwen
Image's union ControlNets). `_use_control_template` binds the staged guide to its
`LoadImage`; Canny sets the template's thresholds, while sketches and other guides
skip its edge detection and the inversion some templates apply to it. The template's
own control weights and estimators download like any template file. A model with
its own control template also skips RF's ControlNet and depth capture
(`image_preparation._own_control_template`).

Without one, Canny, Sketch, Recolour and Control run on the model's text-to-image
template: `_use_control` loads the staged guide image (through `Canny` for Canny),
loads the ControlNet from RF's downloads with `ControlNetLoader` and puts
`ControlNetApplyAdvanced` between the template's positive and negative conditioning
and its sampler or guider, with the tool's strength, start and stop. Depth estimates
the guide's depth with ComfyUI's Depth Anything 3 nodes (`LoadDA3Model`,
`DA3Inference`, `DA3Render`) using the tool's depth model, resolution, resize method,
normalization and dtype, or uses the guide as a depth map when preprocessing is off.
With the Lotus depth model the guide's depth comes from the official Lotus graph instead
(`UNETLoader`, `LotusConditioning`, one `SamplerCustomAdvanced` step from sigma 999,
`ImageInvert`). Templates with a single-conditioning guider (`BasicGuider`, for
example Ideogram 4.6) cannot take a ControlNet. Previews of intermediate images
(a Canny or depth map) are dropped from a template's results.

### Layered output

A Qwen Image Layered request with a source image runs the model class's layer
template (tagged Layer Decompose, for example `image_qwen_image_layered`):
`_use_layers` binds the staged source to its `LoadImage` and the requested layer
count to its layered latent. The template's RGBA layers are kept with their alpha
and returned as one ordered layer group (`layered.outputs`). A request without a
source is refused.

### Hires fix

With Hires fix on, `_use_hires` adds ComfyUI's two-pass graph after the template's
final sampler: the result is upscaled with `LatentUpscaleBy` (Latent) or decoded,
run through the chosen upscale model and re-encoded with the template's VAE, then a
copy of the final sampler refines it with the Hires steps, denoise and seed (for
custom samplers, `SplitSigmasDenoise` on the template's schedule and a new
`RandomNoise`). The settings come from the request with the saved defaults. Templates whose result does not come straight from
one sampler cannot take Hires fix.

### Controls that follow the template

When Create runs a model's template (`comfy_templates.template_roles`), Create shows
only what the template takes: the Sampling table keeps the steps, CFG, sampler and
scheduler rows the template has (Clip skip is never a template input), the negative
prompt appears only when the template has a negative prompt, and RF's native
sampling panel is hidden because the template's own options replace it. Inputs a template does not promote are found on its single
node of the right kind (sampler, scheduler, CFG guider, noise, empty latent, model
loader, text encoder); a linked size such as a `ResolutionSelector` is replaced by
RF's value. A template with two such nodes (Anima's turbo switch) keeps its own steps
and CFG.

### Model modes and options from the templates

**Model options** and **Advanced model options** in the workspaces are built from ComfyUI's
template data for the selected file's ComfyUI class:

- **Modes.** `comfy_templates.modes()` lists what the class's official templates do,
  from their tags (`MODE_TAGS`): text to image, edit, inpaint, outpaint, ControlNet,
  depth, style reference, upscale, background removal, layers, relight and so on.
- **Options per mode.** For each mode RF runs through a template (text to image,
  edit, inpaint: `mode_templates()`), the panel shows that template's own inputs
  beyond the ones RF fills in itself (prompts, seed, size, sampling values, model
  files): for example Ideogram 4.6's magic prompt in both generate and edit, Anima's
  turbo mode and LLLite control strength, Qwen Image 2.1's prompt refinement, Krea 2's
  prompt enhancement and LoRA strength. `comfy_templates.options()` reads them from
  the template's promoted subgraph inputs and top-level primitive nodes, with the
  author's label and ComfyUI's input schema (kind, range, choices) from the node's
  `INPUT_TYPES`; choices whose default is a model file are left to RF's downloads.
- **Advanced options.** The settings of the template's model-specific nodes (every
  node that is not generic plumbing such as loaders, samplers, text encoders, VAE,
  image I/O or latents, `PLUMBING`) are listed under **Advanced model options** in each mode: for
  example Ideogram 4.6's Snapback (change threshold, blur, feather, shade match),
  its magic prompt's sampling (temperature, top k, top p, max length) and its
  scheduler's mu, std and alpha. Values the request fills in (seed, steps, size,
  prompt text) are not listed.

- **Workflow.** `comfy_templates.model_workflows()` lists every official template
  of the class that converts and saves an image here, most used first, by its
  title. **Automatic** lets the request pick (text to image, edit, inpaint, control,
  layers). Any other choice (`comfy_workflow`) runs that template as is: the Image
  tools source and references fill its `LoadImage` nodes in order, and the options
  shown are that template's. Relight, style transfer, albedo or normal estimation,
  upscale and any template ComfyUI adds later run this way with no RF change.

**API.** `workflow` (a template id) and `model_options` (inputs by name or label)
on `POST /v1/images/generations`; `GET /v1/rf/workflows?model=<checkpoint>` lists
each runnable template's id, title, input image count and options.

`WorkspacePage.tsx` renders dynamic template options from `/api/v1/generation/model-config`
whenever the model, workflow, or performance preset changes.
Choices go to the worker as `comfy_template_options`, kept per template id so each
mode applies its own, are coerced to the schema (`option_value`) and bound into the
graph of the template that runs. A flat dict (an API request) matches options by
name, or by label ignoring case and parentheses. The image metadata records them. A new template's
modes and options appear with no RF change; when ComfyUI or its template data
updates, the class map is rebuilt (see Upgrading).

### Sizes and missing files from the template

- **Resolutions:** the template's canvas comes first in Create's size list. It is
  read from the template's `ResolutionSelector` (aspect ratio, megapixels, size
  step) or its empty-latent node; the other orientations are ComfyUI's
  `ResolutionSelector` at the same pixel budget and step, followed by the model's
  own extra canvases (for example Ideogram 4.6's 4K sizes), then publisher sizes from
  the model's Civitai or Hugging Face page.
- **Missing files:** before a job reaches the GPU, the preparation step downloads
  any file the bound template loads that is not installed, using the template's own
  `models` list (Hugging Face URL, folder); each file is pinned to its current
  commit, size and SHA256 and verified (`comfy_templates.download_missing`). Files
  RF replaces with the selected model or components are not fetched. Companions
  that RF's model registry knows are fetched by the existing preparation first.

Create runs only templates ComfyUI tags Text to Image that load no input image.

Requests no template can run are refused with the reason, which the console also
prints (`Create engine: no ComfyUI workflow (...)`): an image tool other than Edit,
Img2Img, Canny, Sketch, Recolour, Control or Depth, inpainting for a model without an
inpaint template, a model without a template, or a template that rejects the request.

## RF's own templates

Some models the pinned ComfyUI runs have no official template. For the ones
worth running, RF ships its own graphs in ComfyUI's saved-workflow format, with an
`index.json` in the official index format, in `ruinedfooocus/resources/comfy_templates/`.
They are ComfyUI's documented example graphs (ComfyUI_examples, and official templates
ComfyUI has since removed or archived), with each loader's `models` list (Hugging Face
URL and folder) added so the files download like any template's. Nothing else about
them is special: the converter, roles, options, downloads, the Models page catalogue
and Create treat them like official templates.

| Template id                      | ComfyUI class       | Source graph                                            | Default files                                                                 |
| -------------------------------- | ------------------- | ------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `rf_image_stable_cascade_t2i`    | `Stable_Cascade_C`  | ComfyUI_examples `stable_cascade` text to image         | Stage C and Stage B checkpoints (Stage A VAE inside B)                        |
| `rf_image_auraflow_t2i`          | `AuraFlow`          | ComfyUI_examples `aura_flow`                            | `aura_flow_0.3` checkpoint                                                    |
| `rf_image_hunyuan_dit_t2i`       | `HunyuanDiT`        | ComfyUI_examples `hunyuan_dit` (1.2)                    | `hunyuan_dit_1.2` checkpoint                                                  |
| `rf_image_hunyuan_image_2_1_t2i` | `HunyuanImage21`    | ComfyUI_examples `hunyuan_image` (base pass)            | fp8 model, Qwen 2.5 VL 7B fp8, ByT5 glyph encoder, VAE                        |
| `rf_image_pixart_sigma_t2i`      | `PixArtSigma`       | AuraFlow example layout with ComfyUI's PixArt loaders   | PixArt-Σ 1024 transformer, T5-XXL (`CLIPLoader` type `pixart`), SDXL VAE      |
| `rf_image_pixart_alpha_t2i`      | `PixArtAlpha`       | as Sigma, with `CLIPTextEncodePixArtAlpha` size inputs  | PixArt-α 1024 transformer, T5-XXL, SD 1.5 VAE                                 |
| `rf_image_cosmos_predict2_t2i`   | `CosmosT2IPredict2` | removed official `image_cosmos_predict2_2B_t2i`         | Cosmos Predict2 2B, old T5-XXL fp8, Wan 2.1 VAE                               |
| `rf_video_cosmos_predict2_i2v`   | `CosmosI2VPredict2` | removed official `video_cosmos_predict2_2B_video2world` | Video2World 2B 480p 16 fps (start image only)                                 |
| `rf_video_mochi_t2v`             | `GenmoMochi`        | archived official `mochi_text_to_video_example`         | Mochi preview fp8, T5-XXL, Mochi VAE                                          |
| `rf_video_svd_i2v`               | `SVD_img2vid`       | archived official `image_to_video`                      | SVD img2vid-XT (25 frames)                                                    |
| `rf_3d_hunyuan3d_v2_mini`        | `Hunyuan3Dv2mini`   | official `3d_hunyuan3d_image_to_model`                  | Hunyuan3D 2 mini all-in-one checkpoint                                        |
| `rf_3d_sdforcer_image_to_model`  | `Trellis2`          | RF's own graph with ComfyUI's Trellis2 nodes            | SDForcer INT8, its shape VAE, TRELLIS.2 texture VAE, DINOv3, MoGe 2, BiRefNet |

Graphs with two samplers or size inputs on several nodes (Stable Cascade, PixArt α)
wrap them in one subgraph whose promoted inputs (prompt, negative prompt, seed, width,
height, ...) fan out to every node that takes them, as official templates do; the
others are flat graphs whose roles sit on single nodes.

**Rules.**

- Ids start with `rf_` (`workflow_templates.RF_PREFIX`); `template_file` looks in the
  official folder first and takes only `rf_` ids from RF's folder, so an RF graph never
  shadows an official one.
- `template_classes.templates_for` returns RF templates for a class only while no
  official template has that class, or for a model file no official template loads
  (SDForcer's is a `Trellis2`). When ComfyUI ships a template for one of them, it
  replaces RF's at once.
- The class map (`resources/comfy_template_classes.json`) holds RF templates' rows
  too: `regenerate` classifies both folders (`generate_all`).

**Admission.** `image_scope.without_template` reads the class map, so a class with an
RF template is admitted like one with an official template; its fixed list of
template-less families only answers before ComfyUI is loaded.

**Verified on an RX 7900 XTX** (Create job API, template defaults, warm ComfyUI, no
VRAM spill into shared memory): PixArt Σ 1024×1024, 20 steps, 2.9 it/s, 13 s, peak
14.3 GB; Cosmos Predict2 2B 1024×1024, 35 steps, 1.24 it/s, 32 s; Hunyuan3D 2 mini from
one image, 80 s, a 0.8 M-vertex mesh. Run as shipped, files downloaded by the job
(time includes the download): AuraFlow 0.3 1024 px, 395 s; Hunyuan DiT 1.2, 144 s;
PixArt α, 54 s; Stable Cascade, 204 s; Hunyuan Image 2.1 at 2048 px, 336 s; SVD-XT,
25 frames at 1024×576, 241 s; Cosmos Predict2 Video2World, 93 frames at 848×480
from one image, 35 steps at 24 s, 814 s; Mochi preview, 37 frames at 848×480, 30
steps at 9 s, 309 s. All eleven RF templates have now run on the GPU.

**Attention on AMD.** ComfyUI hands attention transposed k/v views. AOTriton reads
them up to 7× slower once one head no longer fits in L2 (Cosmos' 38K-token video
step: 111 s, 24 s with contiguous k/v). `comfy_compat.configure_rocm_attention`
copies strided k/v of 2 MiB or more per head before every Torch SDPA call on ROCm
(`contiguous_strided_kv`); ComfyUI does this only for gfx1151.

**Left out.** Direct3D-V3 (an official refine template exists upstream but not yet in
the pinned template data, and each of its three stages loads its own model, which
does not fit one selected model; it arrives with the next template update);
CogVideoX (no ComfyUI-format single-file weights are published, only diffusers
shards); Cosmos 1.0 T2V/I2V (superseded by Predict2); HunyuanVideo I2V and SkyReels
I2V (superseded by HunyuanVideo 1.5, which has templates); Stable Zero123, SV3D
(superseded by Hunyuan3D, Trellis 2 and TripoSplat templates); Z-Image pixel space
(no released weights); Wan 2.2 Animate and SCAIL (replaced by the Wan Animate 2 and
SCAIL 2 templates); FlowRVS (video segmentation without ComfyUI nodes); the Hunyuan
Image 2.1 refiner (a second pass, not a model on its own); and DepthAnything 3, SAM 3
and RT-DETR v4, which are tools that official utility templates and RF's image tools
load with their own nodes.

**Adding one.** Save the graph from ComfyUI (or edit the JSON), add `properties.models`
to each loader with a `https://huggingface.co/<repo>/resolve/main/<path>` URL, add an
entry to `index.json` (tags such as `Text to Image` or `Image to Video` decide the
modes), run `python tools/update_template_classes.py`, then `tools/comfy_coverage.py
--only <id>` and `python tools/check_cpu.py test_rf_templates.py`.

## Coverage

With template data `0.1.157`, 96 of the 104 converted image templates validate except
for model files or input images that are not installed. The other 8 take the image
editor's state (`Painter`, `editor_state`) or a dynamic-group input; RF replaces the
`Painter` of an inpaint template with its own mask, so Anima's inpaint template runs.
`SaveImageAdvanced` outputs run as a plain `SaveImage`, since RF writes its own files
and metadata. Templates whose only output is a mask, video or text are not image
templates.

Measured on an RX 7900 XTX: the official Anima template with `anima-base-v1.0` at
1024×1024, 30 steps, takes 27 s cold and 19 s warm.

## How to use

```python
from ruinedfooocus.backends.comfy import workflow_templates as wt, workflow_runner

workflow = wt.load(wt.templates_root() / "image_anima_base_v1.json")
prompt = wt.bind(workflow, {"text": "a red fox in snow", "seed": 42, "width": 1024, "height": 1024})
files = workflow_runner.run(prompt, workflow.outputs)
```

ComfyUI must be initialised first (RF's startup does this).

## How to test

Run the smoke tests with `python tools/check_cpu.py`, then check the feature in the app.

## Upgrading

A new ComfyUI or template release needs no change when the test above still passes.
When the installed template data has a different version than the class map, the app
rebuilds the map once in the background on the first lookup (online; it is written to
`cache/native-snapshots/`), and templates are used from then on. To refresh the
bundled copy for a new pin, run `python tools/update_template_classes.py` (it maps RF's
own templates too). After an update, check whether ComfyUI now ships a template for a
class RF covers: the official one takes over, and RF's graph can be removed.
If its share of valid templates drops, the failing template names are listed: extend
the converter for the new construct rather than adding per-template code.
