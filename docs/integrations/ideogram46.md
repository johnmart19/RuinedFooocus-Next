# Ideogram 4.6

RF runs Ideogram 4.6 through native ComfyUI (the `Ideogram46` config class of the
pinned v0.48.2), following the official
[`image_ideogram_4_6_text_to_image.json`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_ideogram_4_6_text_to_image.json)
and
[`image_ideogram_4_6_image_edit.json`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_ideogram_4_6_image_edit.json)
templates.

## What is implemented

| Part         | Behaviour                                                                                                                                                                                   |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Recipe       | `resources/defaults/image/native-ideogram46.json`, selected for any file the native detector classifies as `Ideogram46`                                                                     |
| Sampling     | `BasicGuider` (no negative pass, CFG 1), Euler, 12 steps, `Ideogram4Scheduler` with mu 1.25, std 2.25, alpha 0.25; the native node computes the size term `mu + alpha * log(pixels / 512²)` |
| Components   | Qwen3-VL 8B text encoder (`clip_qwen3vl_8b`, CLIP type `IDEOGRAM4`) and the Flux 2 VAE                                                                                                      |
| Model gate   | 4.6 and Ideogram 4 both load as `model_base.Ideogram4`; `require_model` checks the config class, so neither recipe samples the other model                                                  |
| Sizes        | 1, 2 and 4 MP presets plus 3840×2160, 2160×3840 and 2880×2880 (multiples of 16); the API allows up to 4096 px per side and 3840×2160 pixels for this family (2048 px and 4 MP for others)   |
| Prompts      | SD weights `(text:1.5)` and `\(` escapes are unwrapped to plain text before encoding (`ideogram_prompt_weights_removed` in metadata); plain parentheses stay; styles are applied as text    |
| Magic prompt | optional; writes an aspect-aware caption with the native `Ideogram46MagicPrompt` node, then encodes the caption                                                                             |
| Editing      | `ideogram46-edit` recipe: source plus up to 15 references through `ReferenceMultiLatent`, then `Ideogram46Snapback`                                                                         |
| Memory       | the 9.9 GB text encoder moves to system RAM after encoding (setting **Text encoder after encoding**, Auto); a new magic-prompt caption first unloads the other models                       |

## How to use it

**Weights.** The catalogue entry (`model_catalogue/gated_ideogram46.json`) downloads
`ideogram_4.6_int8_convrot.safetensors` (9,588,217,306 bytes, SHA-256 `065b12b2…d5af`) from
[ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)
at revision `d93b2476272e07ca999f8931ed950b7d8691c2ac`. The repository is gated under
Ideogram's non-commercial license: accept it on Hugging Face, then run `hf auth login`
or set `HF_TOKEN`. The download is checked against the size and hash. Without access,
place the file in `models/diffusion_models`. The diffusers-format
[Ideogram-4.6-dev-fp8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) release
is not a catalogue download; RF loads the ComfyUI single-file layout.

**Controls.** With Ideogram 4.6 selected, Create and the Editor show:

- **Ideogram 4.6 options**, open directly after Sampling: **Magic prompt**, **Snapback**,
  **Snapback change threshold** (0–255, default 15), **Snapback blur** (0–64, default 8),
  **Snapback feather** (0–512, default 60), **Snapback shade matching** (default on)
  and the schedule values;
- a Sampling table with steps, sampler and scheduler only;
- a **Seed** section instead of the negative prompt.

CFG, Clip skip, the negative prompt, CFG normalization, the CFG guidance modes and PAG
are hidden because they cannot change the image; the request always sends CFG 1. The
same rule applies to every recipe that samples through `BasicGuider` (also Flux 2).
Edit strength is hidden for models that edit natively. Selecting another model
restores its own controls.

**Magic prompt.** Off by default; with it off, prompts are encoded exactly as typed,
which suits exact copy, hex codes and JSON captions. With it on, the magic-prompt LoRA
(`qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`, 840,052,936 bytes,
SHA-256 `6619532a…70c0`, same gated repository) is applied to the text encoder only
(`strength_model` 0, `strength_clip` 1). The caption is written once per prompt, size,
LoRA file and loaded encoder and reused for the following images; each image keeps
its own seed. Metadata records `ideogram_magic_prompt_caption` and
`ideogram_magic_prompt_caption_seed`; prompt scheduling syntax is not applied to a
caption. The LoRA is not listed in the LoRA browser or the API LoRA list and cannot be
requested by name, because as an ordinary LoRA it would also patch the image model.

**Editing.** The Editor's _Edit with a prompt_, Create's _Edit_ tool and the API
(`controlnet: {"type": "edit"}`) use `ideogram46-edit` (Edit recipe "Ideogram 4.6
edit"; Automatic picks it). With the magic prompt on, the node reads the references
and writes an edit instruction. Snapback restores pixels whose blurred colour moved
less than the threshold, so unedited areas keep the source pixels; `ideogram_snapback`
in the metadata records whether it applied.

**API fields:** `ideogram_magic_prompt`, `ideogram_snapback_enabled`,
`ideogram_snapback_threshold`, `ideogram_snapback_blur`, `ideogram_snapback_feather`,
`ideogram_snapback_shade_match`. Omitted values use the official defaults; out-of-range
values are rejected.

**Saved settings.** A Create **Saved settings (PNG)** preset with sampling restores the
magic prompt, Snapback and schedule values only while the preset's own model is
selected. Gallery **Reuse full setup** fills the Gallery draft and leaves Create alone.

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
model, the Qwen3-VL 8B `fp8_scaled` encoder and the Flux 2 VAE, nothing else on the GPU:

| Request                                   | Time                          | Peak memory           |
| ----------------------------------------- | ----------------------------- | --------------------- |
| 1024×1024, 12 steps                       | 13.6–15.7 s (33.8 s cold)     | 17 GB                 |
| 3840×2160 or 2160×3840, 12 steps          | 230–252 s (about 17 s/step)   | about 21 GB, no spill |
| 1024×1024 with a new magic-prompt caption | 89.5 s (caption ~18 tokens/s) | 17.5 GB               |
| Three images, one caption                 | 113.7 s                       | 17.5 GB               |
| 4K with magic prompt                      | about 310 s                   | 21.3 GB               |
| Native edit with magic prompt, 1024²      | 65.9 s                        | —                     |

At 4K, attention over 32,400 tokens is the limit (0.56 s per call × 34 layers × 12
steps with PyTorch's fused kernel). On Windows the AMD driver pages overflowing VRAM
into shared memory instead of failing, so a resident text encoder or diffusion model
roughly doubles 4K time or slows captions to a few tokens/s; the offload and unload
above prevent it. Another GPU workload (a game) has the same effect.

## How to test

- CPU: `python tools/check_cpu.py test_ideogram46.py` covers detection, the model
  gate, the schedule against the native node at 1024² and 4K, weight stripping,
  magic-prompt caching, Snapback validation, control visibility and LoRA listing.
- UI (CPU, isolated profile): select Ideogram 4.6 and another model and confirm the
  controls above appear and disappear.
- GPU: generate 1024² with and without the magic prompt and one 4K image; check the
  metadata for `native-ideogram46`, `BasicGuider`, the schedule values and CFG 1, and
  watch shared GPU memory stay near zero.

## How to upgrade

- New ComfyUI pin: rerun the [coverage audit](native-model-coverage.md#optional-pinned-source-inventory-audits),
  diff the two templates above against the recipe (guider, scheduler profile, steps,
  magic-prompt and Snapback inputs) and rerun `test_ideogram46.py`.
- New weights: update the entry in `model_catalogue/gated_ideogram46.json` with the
  revision, size and SHA-256 from the repository's LFS manifest, then run a GPU check.
