# ComfyUI-GGUF in templates

GGUF image models run through [ComfyUI-GGUF](https://github.com/molbal/ComfyUI-GGUF)'s
own loader nodes. RF has no quantization code of its own.

## How it works

- **Checkout:** bootstrap clones ComfyUI-GGUF into `repositories/molbal_comfyui_gguf`
  next to ComfyUI and updates it with the native update channel
  ([ComfyUI and llama.cpp updates](native-updates.md)).
- **Registration:** the checkout is imported as the `molbal_comfyui_gguf` package, not
  from ComfyUI's `custom_nodes`, so `backends/comfy/rf_nodes.register_gguf` adds its
  `NODE_CLASS_MAPPINGS` to ComfyUI when the workflow runner starts.
- **Templates:** when the selected model or a component is a `.gguf` file,
  `comfy_templates` swaps the template's loader for the GGUF one:
  `UNETLoader` → `UnetLoaderGGUF` (folder `unet_gguf`), `CLIPLoader` → `CLIPLoaderGGUF`
  (`clip_gguf`) and `VAELoader` → `VAELoaderGGUF` (`vae_gguf`).
- **Chat:** chat models use llama.cpp, not ComfyUI-GGUF.

## How to test

Run `python tools/check_cpu.py test_comfy_template_route.py`, then generate with a GGUF
model (for example Qwen Image 2.1 Q4_K_M) from Create.

## Upgrading

The native update channel moves ComfyUI-GGUF with ComfyUI. If a new release renames a
loader node, update the names in `comfy_templates.GGUF_COMPONENT_LOADERS` and the model
loader swap.
