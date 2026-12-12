# Ideogram 4.6

RF runs Ideogram 4.6 through native ComfyUI (v0.48.2's `Ideogram46` class), following
the official
[`image_ideogram_4_6_text_to_image.json`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_ideogram_4_6_text_to_image.json)
template (`comfyui_workflow_templates_json==0.1.157`, SHA-256 `d19e86a6…dc120`).

## Route

- **Recipe:** `resources/defaults/image/native-ideogram46.json` ("Native Ideogram 4.6").
  It is the default for the native configuration, so any file the native detector
  classifies as `Ideogram46` selects it.
- **Sampling:** one model through `BasicGuider`, no CFG (sampler CFG must be 1), Euler,
  12 steps, and `Ideogram4Scheduler` with the 4.6 profile: mu 1.25, std 2.25,
  alpha 0.25. RF computes the schedule with the native node, so the resolution
  term (`mu + alpha * log(pixels / 512²)`) follows the requested size.
- **Components:** the Qwen3-VL 8B text encoder (`clip_qwen3vl_8b`, CLIP type
  `IDEOGRAM4`) and the Flux 2 VAE, the same roles as Ideogram 4. The official
  workflow uses the `int8_convrot` encoder; the catalogue's `fp8_scaled` Qwen3-VL 8B
  encoder fills the same role.
- **Model gate:** 4.6 loads as `model_base.Ideogram4`, like Ideogram 4. Only the
  native config class (`Ideogram46`) separates them, and `require_model` checks it,
  so an Ideogram 4 plan never samples a 4.6 model or the other way round.
- **Sizes:** presets cover 1 MP, 2 MP and 4 MP, plus 4K (3840×2160, 2160×3840,
  2880×2880). All are multiples of 16. The API's native canvas limit for this
  family is 4096 px per side and 3840×2160 pixels in total (other families keep
  2048 px and 4 MP).

Ideogram 4.6 samples through BasicGuider at CFG 1 with no negative pass, so CFG
normalization, the CFG guidance modes (CFG-Zero*, TCFG, Mahiro, APG, FreSca,
RescaleCFG) and PAG cannot change its images: on 2026-12-12 each gave a pixel-identical
result to the plain run, and PAG doubled the time. Image guidance hides them, and the
request drops them, for every recipe that samples through BasicGuider (Ideogram 4.6,
Flux 2); LCM noise, differential diffusion and VAE
decoding stay available.

### Prompts written for SDXL anime models

Ideogram 4.6 reads prompts with the Qwen3-VL language model and has no negative pass:

- **Negative prompt:** not used, including a style's negative part. While a model
  without a negative pass is selected, Create and the Editor hide the negative prompt
  and its auto option and title the section **Seed**.
- **Weights:** the 4.6 tokenizer does not parse `(text:1.5)` or `\(` escapes, so RF
  unwraps them to plain text before the magic prompt and encoding
  (`ideogram_prompt_weights_removed` in the metadata). Plain parentheses stay, as 4.6
  renders requested text literally. Ideogram 4's tokenizer parses weights itself.
  Booru tags and quality tags are read as words.
- **Styles:** applied as text before encoding and before the magic prompt. Name the medium
  in tag-only prompts: the magic prompt's brief must choose photograph, illustration, 3D
  render or graphic design, and without a hint it chose photograph.

On 2026-12-12 the Nova Anime prompt and negative of a 960×1680 SDXL image, pasted
unchanged, gave an anime image at 1152×1728 in 44 s; with the magic prompt it became
"A photograph of a young blonde woman…". With **Style: sai-anime** both stayed anime.
The same prompt with that style at native 3840×2160 and 2160×3840 took 230 s and 233 s
(about 21 GB peak, 0.5 GB shared, compute 91–95%) with clean line art at full size. The
negative's "cleavage cutout" still appeared, as the negative prompt is unused.

Those first 4K images showed the limits of a tag prompt written for a portrait: the
vertical one extended her left arm instead of the right, and the horizontal one tilted
the whole scene about 30°. The same tilt appeared at 1728×1152, so the cause was the
prompt, not the resolution: a tag prompt says nothing about the canvas shape. With the
**magic prompt and Style: sai-anime**, the caption is written for the requested aspect
ratio and names the arm. The vertical image then extended the right arm (313.9 s), and
the horizontal one, with the prompt's "dutch angle" removed, came out level with the
right arm extended (310.4 s); both 21.3 GB peak, 0.5 GB shared. For a wide frame, drop
camera tilts written for a portrait.

### Controls shown for Ideogram 4.6

With Ideogram 4.6 selected, **Ideogram 4.6 options** (magic prompt, Snapback and the
schedule parameters) open directly after Sampling in Create and the Editor rather than
inside More options. The Sampling table lists steps, sampler and scheduler only: CFG
must be 1 for this recipe and its encoder chooses its own layers, so the CFG and Clip
skip rows are left out and the request sends CFG 1. The SDXL refiner handoff export is
shown only for SDXL models. Choosing another model, such as Anima or SDXL, hides the
Ideogram options and restores the negative prompt, CFG and Clip skip.

## Magic prompt

**Magic prompt** (Create → Native sampling, shown only for Ideogram 4.6; API
`ideogram_magic_prompt: true`) runs the native `Ideogram46MagicPrompt` node first.
As in the official template, the magic prompt LoRA is applied to the Qwen3-VL text
encoder only (`strength_model` 0, `strength_clip` 1); the node writes a JSON caption
for the requested aspect ratio and seed, and the unmodified encoder then encodes
that caption. The original prompt stays in the image metadata and the caption is
recorded as `ideogram_magic_prompt_caption`. Prompt scheduling syntax is not
applied to a caption. The caption is written once per prompt, size, LoRA file and
loaded encoder and reused for the following images, so a run of images shares one
caption (and its encoded conditioning) while each image keeps its own sampling seed;
`ideogram_magic_prompt_caption_seed` records the seed that wrote it. Changing the
prompt or size, or reloading the encoder, writes a new caption. It is off by default; with it off, prompts are encoded as
written, which is the template's mode for exact copy, hex codes and JSON captions.

The LoRA (`qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`,
840,052,936 bytes, SHA-256 `6619532a…70c0`) comes from the same gated repository and
is captured with the request, like any other prepared file. It is not offered in the LoRA
browser or the API's LoRA list and cannot be requested by name: as an ordinary LoRA
it would also patch the image model.

On 2026-12-12 the six-word prompt "a cosy bookshop cafe poster that says READ MORE"
produced a detailed caption and a poster with "READ MORE" rendered exactly; the
model also adds its own supporting text. On an otherwise idle GPU a magic-prompt
request at 1024×1024 took 89.5 s: the caption (about 1,400 tokens over two passes)
runs at about 18 tokens/s with the encoder and LoRA fully on the GPU, and the image
then takes about 17 s. Earlier runs at 1.7–3.5 tokens/s were measured while a game
was using the same GPU. Three images from one request took 113.7 s in total: the
caption once (about 75 s), then 13–15 s per image with seeds 21–23, giving three
distinct posters of the same brief (17.5 GB peak, no spill).

Writing a new caption first moves the other loaded models, such as the diffusion
model from an earlier image, to system RAM; sampling loads them back. ComfyUI's load
estimate does not count the generation's working memory, and with the diffusion model
still resident a caption on 2026-12-12 overflowed into shared memory (5 tokens/s,
8.7 GB spilled, stopped after 5 minutes). With the release, two magic-prompt images
right after a plain image took 103 s (17.6 GB peak, 0.5 GB shared). A reused caption
leaves the models in place.

A Create **Saved settings (PNG)** preset whose mode includes sampling also restores the
image's magic prompt, Snapback and schedule settings, but only while the preset's own
model is selected; with another model they keep the current values. Gallery **Reuse
full setup** fills the Gallery draft instead and leaves Create unchanged.

## Image editing

Ideogram 4.6 edits natively, following the official
[`image_ideogram_4_6_image_edit.json`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_ideogram_4_6_image_edit.json)
template. The **Editor**'s _Edit with a prompt_, Create's image tool _Edit_ and the API
(`controlnet: {"type": "edit"}`) all use the `ideogram46-edit` recipe (Edit recipe
panel: "Ideogram 4.6 edit"; Automatic picks it for 4.6). The source image and up to
fifteen more references are encoded with the Flux 2 VAE and appended to the ordinary
text conditioning (`ReferenceMultiLatent`, as Flux.2 references do). With the magic
prompt on, the node reads the references and writes an edit instruction instead of
a scene caption. After decoding, the native `Ideogram46Snapback` restores pixels whose
blurred colour moved by less than 15 levels (blur 8, feather 60, shade matching), so
unedited areas keep the source pixels; `ideogram_snapback` in the metadata records
whether it applied. Edit strength does not apply to native editing, so the Editor hides it for any model that edits natively and says why.

The Snapback settings sit in Create's and the Editor's **Native sampling** panel and are
shown only for Ideogram 4.6: **Snapback** (on by default), **Snapback change threshold**
(0–255, default 15), **Snapback blur** (0–64, default 8), **Snapback feather** (0–512,
default 60) and **Snapback shade matching** (default on). The API accepts the same
values as `ideogram_snapback_enabled`, `ideogram_snapback_threshold`,
`ideogram_snapback_blur`, `ideogram_snapback_feather` and
`ideogram_snapback_shade_match`; omitted values use the official defaults. Ideogram 4 and
other models keep their own edit or image-to-image behaviour.

On 2026-12-12 the API changed the sky of a 1024² Kyoto poster to a starry night with
the magic prompt (65.9 s): the caption was an edit instruction, the title, pagoda,
border and footer stayed, and the bottom 20% of the image was pixel-identical to the
source. In the Editor, "Make the two flying cranes golden" (magic prompt off) recoloured
only the cranes, with Snapback applied.

## Weights and access

The catalogue offers `ideogram_4.6_int8_convrot.safetensors` (9,588,217,306 bytes,
SHA-256 `065b12b2…d5af`) from
[ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)
at revision `d93b2476272e07ca999f8931ed950b7d8691c2ac`. The identity comes from the
repository's public LFS manifest. The repository is gated under Ideogram's
non-commercial license: request access on Hugging Face, then sign in with
`hf auth login` or set `HF_TOKEN`; the download is still checked against that size
and hash. Without access, place the file in `models/diffusion_models`.

Its entry lives in `model_catalogue/gated_ideogram46.json` rather than with the
public modern downloads, because the gated header could not be read for the usual
bounded header evidence.

[ideogram-ai/Ideogram-4.6-dev-fp8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8)
is the diffusers-format release (sharded transformer and text encoder). RF loads the
ComfyUI single-file layout above; the diffusers layout is not a catalogue download.

## Evidence

On 2026-12-12 an AMD Radeon RX 7900 XTX ran the catalogue's
`ideogram_4.6_int8_convrot.safetensors` with the Qwen3-VL 8B `fp8_scaled` text
encoder and the Flux 2 VAE, all downloaded through RF's verified downloader, via
`/v1/images/generations`:

- 1024×1024, seed 42, a fashion-poster prompt with two quoted text lines: 33.8 s
  including model load. Both lines were rendered exactly. The image metadata
  records `native-ideogram46`, `BasicGuider`, mu 1.25 / std 2.25 / alpha 0.25,
  12 steps, CFG 1 and Euler.
- 3840×2160 native, seed 7, a travel poster with a headline and a small caption:
  512.8 s with the text encoder still on the GPU (3 GB paged into shared memory),
  251.6 s once it is offloaded after encoding (16.8 s per step, no spill). Both texts were exact and sharp at full resolution, with no tiling seams.

Before the weights were available: RF's model inspection classified a 4.6-layout
checkpoint as `Ideogram46` and selected this recipe; a one-layer model at the real
4.6 widths loaded and sampled on CPU through RF's `sample()`; RF's sigmas matched
the native node at 1024² and 3840×2160.

Run `python tools/check_cpu.py test_ideogram46.py`.
