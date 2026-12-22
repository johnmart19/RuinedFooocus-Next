# Background removal

Background removal uses ComfyUI's own nodes: `comfy.bg_removal_model.load` for the
model and `RemoveBackground` for the mask (`features/image_processing/native_background.py`).
It runs on the image device.

- **Model:** `models/images/background_removal/birefnet.safetensors` (BiRefNet). It is
  downloaded on first use from the Comfy-Org repository listed in
  `resources/model_catalogue/background_removal.json`. Other BiRefNet safetensors in
  that folder appear as **Background model**.
- **Where it is used:** **Edit & Inpaint → Remove background**, the Gallery's remove-background
  action, the API's `rembg` tool and "transparent background" generations, which cut
  out the generated image afterwards (`features/generation/transparent_output.py`).
- **Saved settings:** `rembg_native_model` (empty means BiRefNet) and `rembg_force`
  (cut out even when the image already has transparency).

An image that already has transparent pixels is returned unchanged unless
`rembg_force` is set.
