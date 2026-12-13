# MiniMax H3 Image

MiniMax H3 Image (ComfyUI class `MiniMaxH3Image`) runs through ComfyUI's official
templates, like every model that has them (see [ComfyUI templates engine](comfy-templates.md)):

- **Text to image:** `image_minimax_h3_image_t2i`, with its prompt enhancement
  (**Enable pe**) as a Model option.
- **Edit:** `image_minimax_h3_image_edit` for one source, and
  `image_minimax_h3_image_character_swap` when a second picture is supplied. Describe
  the pictures in the prompt as `<Picture 1>`, `<Picture 2>`.

The templates bring MiniMax's PDD sampling and its 32B conditioning encoder and image
VAE; missing files download on first use. Image tools keep image-to-image hidden for
this model. RF's own pipeline refuses MiniMax H3 Image
(`native_workflow_admission.require_available_image_workflow`), and the model's
detection keeps it apart from the MiniMax video checkpoints.

The API's `minimax_image_context` (saved provenance of the earlier native graph) is
accepted and ignored; send references as images.

## How to test

`python tools/check_cpu.py test_native_045_roles.py test_image_tool_startup.py`
covers detection, admission and the Image tools capabilities. A GPU check needs the
model and its 32B encoder, which are not installed by default.
