# Ideogram 4.6

RF runs Ideogram 4.6 through ComfyUI's official templates
[`image_ideogram_4_6_text_to_image.json`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_ideogram_4_6_text_to_image.json)
and
[`image_ideogram_4_6_image_edit.json`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_ideogram_4_6_image_edit.json)
(see [ComfyUI templates engine](comfy-templates.md)); the model's ComfyUI class is
`Ideogram46`.

## What is implemented

| Part         | Behaviour                                                                                                                                                                                   |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Generation   | the text-to-image template: `BasicGuider` (no negative pass, CFG 1), Euler, 12 steps, `Ideogram4Scheduler` (mu 1.25, std 2.25, alpha 0.25)                                                  |
| Editing      | the edit template: the source through `ReferenceMultiLatent`, then `Ideogram46Snapback`                                                                                                     |
| Magic prompt | the templates' own `Ideogram46MagicPrompt` switch, a template option                                                                                                                        |
| Sizes        | the template's canvas first, plus 3840×2160, 2160×3840 and 2880×2880; the API allows up to 4096 px per side and 3840×2160 pixels for this family                                            |
| Prompts      | SD weights `(text:1.5)` and `\(` escapes are unwrapped before encoding, since its encoder reads them literally (ComfyUI's answer, `backends/comfy/text_weights.py`); plain parentheses stay |
| Memory       | the 9.9 GB text encoder moves to system RAM after encoding (setting **Text encoder after encoding**, Auto)                                                                                  |

## How to use it

**Weights.** The catalogue entry (`model_catalogue/gated_ideogram46.json`) downloads
`ideogram_4.6_int8_convrot.safetensors` (9,588,217,306 bytes, SHA-256 `065b12b2…d5af`) from
[ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)
at revision `d93b2476272e07ca999f8931ed950b7d8691c2ac`. The repository is gated under
Ideogram's non-commercial license: accept it on Hugging Face, then run `hf auth login`
or set `HF_TOKEN`. The download is checked against the size and hash. Without access,
place the file in `models/images/diffusion_models`. The diffusers-format
[Ideogram-4.6-dev-fp8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) release
is not a catalogue download; RF loads the ComfyUI single-file layout.

**Controls.** With Ideogram 4.6 selected, Create shows its **Model options**: Text to
image and Edit, each with **Magic prompt**, and under **Advanced** the template's
node settings: Snapback change threshold (default 15), blur (8), feather (60) and
shade match (on) for edits, the magic prompt's temperature, top k, top p and max
length, and the scheduler's mu, std and alpha. The Sampling table shows steps,
sampler and scheduler only, and the negative prompt is hidden (the section reads
**Seed**): `BasicGuider` has no negative pass and the template always uses CFG 1.

**Magic prompt.** The templates turn it on by default. It applies the magic-prompt
LoRA (`qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`, same gated
repository) to the text encoder only; the template downloads it on first use. That
LoRA is not listed in the LoRA browser or the API LoRA list and cannot be requested
by name (`prompt_weights.FEATURE_LORAS`), because as an ordinary LoRA it would also
patch the image model. Writing the caption takes 26-45 s on an RX 7900 XTX. It
depends on the prompt and the picture's shape alone, so RF writes it once for every size of
that shape (`caption_by_shape`) and keeps it while it runs, also after other models
(`backends/comfy/captions.py`).

**Editing.** The Editor's _Edit with a prompt_, Create's _Edit_ tool and the API
(`controlnet: {"type": "edit"}`) run the edit template. Snapback restores pixels whose
blurred colour moved less than the change threshold, so unedited areas keep the
source pixels.

**API fields.** Template options go in `comfy_template_options` (by option name or
label). The older fields `ideogram_magic_prompt`, `ideogram_snapback_threshold`,
`ideogram_snapback_blur`, `ideogram_snapback_feather` and
`ideogram_snapback_shade_match` are still accepted and become those options
(`comfy_templates.legacy_options`); `ideogram_snapback_enabled: false` sets the
change threshold to 0, which restores no pixels. `native_edit_recipe:
"ideogram46-edit"` is read as Automatic.

### Prompting

- Name the medium in tag-only prompts (or add a style such as **sai-anime**): the
  magic prompt must choose photograph, illustration, 3D render or graphic design,
  and without a hint it picks photograph.
- Booru and quality tags are read as words; negative prompts and a style's negative
  part are not used, so describe what you want instead.
- A tag prompt says nothing about the canvas shape. For a wide frame, drop camera
  tilts written for a portrait ("dutch angle"), or the model tilts the scene to fit;
  the magic prompt writes the caption for the requested aspect ratio.

## Performance

Measured on an RX 7900 XTX (24 GB, Windows, ROCm 10.2) with the catalogue's int8
model, the Qwen3-VL 8B encoder and the Flux 2 VAE, nothing else on the GPU:

| Request                          | Time                        | Peak memory           |
| -------------------------------- | --------------------------- | --------------------- |
| 1024×1024, 12 steps              | 13.6–15.7 s (33.8 s cold)   | 17 GB                 |
| 3840×2160 or 2160×3840, 12 steps | 230–252 s (about 17 s/step) | about 21 GB, no spill |
| 4K with magic prompt             | about 310 s                 | 21.3 GB               |
| Edit template, 1184×1760         | 115 s                       | —                     |

At 4K, attention over 32,400 tokens is the limit (0.56 s per call × 34 layers × 12
steps with PyTorch's fused kernel). On Windows the AMD driver pages overflowing VRAM
into shared memory instead of failing, so a resident text encoder or diffusion model
roughly doubles 4K time or slows captions to a few tokens/s; the encoder offload
above prevents it. Another GPU workload (a game) has the same effect.

## How to test

- CPU: `python tools/check_cpu.py test_template_options.py`
  covers detection, the model gate, the schedule against the native node, the legacy
  field mapping, weight stripping and LoRA listing.
- UI (CPU, isolated profile): select Ideogram 4.6 and another model and confirm
  Model options and its Advanced section appear and disappear.
- GPU: generate 1024² with and without the magic prompt and one 4K image, and run
  one edit.

## How to upgrade

- New weights: update the entry in `model_catalogue/gated_ideogram46.json` with the
  revision, size and SHA-256 from the repository's LFS manifest, then run a GPU check.
