# Named native ControlNet recipes

For a ControlNet tool in **Create → Image tools**, **Native ControlNet recipe** offers
family-specific choices:

- **Union mode** selects Auto or a named mode on an ordinary SDXL/Flux Union
  ControlNet. Select local weights, then add the ordinary tool's guide.
  `SetUnionControlNetType.execute` copies the ControlNet before setting its mode;
  `ControlNetApplyAdvanced` receives that copy. A mode outside the selected weights'
  embedding table is rejected.
- **Qwen AliMama inpaint / outpaint** requires ordinary Qwen Image, a compatible
  68-input ControlNet, and its 16-channel, spatial-factor-eight RGB VAE. Select
  **ControlNet / T2I adapter**, its local file and this recipe. Upload the dedicated
  source and white-edit/black-preserve mask, or choose **Extend canvas** and its
  separate edge controls. AliMama uses `ControlNetInpaintingAliMamaApply.execute`.

Model-specific control patches (Anima LLLite, Qwen DiffSynth, Z-Image Fun) run
through those models' own ComfyUI ControlNet templates instead, chosen by Image tools
→ Control, Canny or Depth (see [ComfyUI templates engine](comfy-templates.md)).
Qwen Image 2.1 **Fun ControlNet Union** remains the distinct
[Image 2.1 workflow](native-special-image-workflows.md#qwen-image-21-fun-controlnet-union).

## Request, geometry and lifecycle

`features/image_editing/native_control_recipes.py` and `ui_control_recipes.py` own
the recipes; capture lives in `features/generation/image_preparation.py`, execution
in `image_pipeline.py`. Queued images are oriented copies; existing controls use
their prepared ControlNet reader and exact captured file identity.

AliMama source denoise defaults to 1 and accepts values greater than zero through 1,
independently of control strength. The dedicated source is encoded with native
`VAEEncode`; a painted mask is attached through `SetLatentNoiseMask`. Canvas
extension freezes its exact source-plus-border dimensions before queueing; compute
calls native `ImagePadForOutpaint` once, encodes the full canvas without a latent
noise mask and blends the original pixels back outside the generated border.
Automatic upscale is disabled for this recipe.

## Defaults, Library and API

Saving Create defaults stores the recipe, local filenames and numeric settings, never
uploads. Plain Library actions clear named control recipes and their uploads; **Use
full setup** restores the saved recipe settings. The image request schema exposes
`control_recipe`, `control_union_type`, `control_inpaint_*` and `control_outpaint_*`;
the per-model capabilities list `control_recipes`. AliMama uses
`control_recipe=alimama-inpaint`,
`controlnet={"type":"control","model":"local-alimama.safetensors"}`,
`control_inpaint_image` and `control_inpaint_mask` (white regenerates); for extension
set `control_inpaint_mode=outpaint` and positive `control_outpaint_left/top/right/bottom`.

## How to test

```sh
python tools/check_cpu.py test_native_control_recipes.py test_control_model_selection.py test_library_editing_workflow.py test_image_request_isolation.py
```
