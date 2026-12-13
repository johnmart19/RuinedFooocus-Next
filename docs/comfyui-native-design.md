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

## Model browser (Models → By task)

- Pick a task: the templates for it, with picture, title, total size and how
  much is still missing.
- Each template shows its files (folder, size, installed or not) and an
  estimated VRAM need: the largest model file loaded at once plus working
  memory at the template's canvas, compared with this PC's VRAM ("fits" or
  "uses system RAM, slower").
- **Download** queues every missing file (hash-checked, shared with other
  templates that use it). **Use** opens Create or the Editor with that model
  and workflow selected.
- The template's options (magic prompt, turbo mode, style strength, prompt
  enhancement, Snapback…) are listed, and appear in Create's Model options or
  the Editor when the model is chosen.

Civitai and Hugging Face models are classified by ComfyUI the same way and
run on the templates of their class; a Civitai API key (Settings → Connections & API) lets RF download files Civitai serves only to signed-in users.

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
