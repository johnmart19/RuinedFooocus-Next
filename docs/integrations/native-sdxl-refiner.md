# SDXL base/refiner handoff

Select an ordinary SDXL base as the image model. The contextual **SDXL base →
refiner** panel selects an installed SDXL refiner and a switch step, from one
through total steps minus one (blank or 0 hands off at four fifths of the steps).
Refiner CFG is optional: blank keeps the base CFG and zero is an explicit
override. A split refiner can use an explicit installed CLIP-G encoder; a bundled
refiner keeps its embedded encoder. Switching to a different model family
disables the refiner selection without changing CFG or split values.

## How it runs

`generation/sdxl_refiner.py` validates the settings against the effective total
from `custom_steps` and captures a frozen `RefinerPlan` with both checkpoints and
the separate encoder when one is selected. The handoff runs inside SDXL's ComfyUI
template (`comfy_templates._use_refiner`), the same graph as ComfyUI's official
`sdxl_refiner_prompt_example`:

- the template's `KSampler` becomes a `KSamplerAdvanced` base pass from step 0 to
  the switch step that returns its leftover noise;
- a `CheckpointLoaderSimple` loads the refiner, and its CLIP (or a `CLIPLoader`
  for the selected CLIP-G) encodes the same positive and negative prompts;
- a second `KSamplerAdvanced` continues from the switch step to the end without
  adding noise, with the refiner CFG;
- the template's VAE decodes the refined latent.

The native pipeline refuses refiner requests, so a request that another option
keeps there reports why. Hires fix after a refiner pass is not combined.

## API and saved settings

UI, API and Library setup replay use `sdxl_refiner_model`,
`sdxl_refiner_switch_step`, `sdxl_refiner_cfg` and `sdxl_refiner_clip`.
stable-diffusion.cpp requests refuse staging.

## How to test

`python tools/check_cpu.py test_template_sources.py test_sdxl_refiner.py` covers
the handoff graph, settings and capture. On the GPU, SDXL base 1.0 with
`sd_xl_refiner_1.0` at 50 steps runs 40 base and 10 refiner steps in about the
same time as base alone, with finer detail from the refiner pass.
