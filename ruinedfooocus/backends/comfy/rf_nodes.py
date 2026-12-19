"""RF features with no ComfyUI node, registered as nodes so templates can use them.

Each node keeps ComfyUI's own conventions (BHWC images in [0, 1], interruption
through ``comfy.model_management``), so a template graph treats it like any
built-in node. Registration happens once, after ComfyUI's built-in nodes.
"""

FSR_VERSIONS = ("fsr4", "fsr3", "fsr2", "fsr1")


class RFAMDFSRUpscale:
    """AMD FSR spatial upscaling of an image batch to an exact size."""

    CATEGORY = "RuinedFooocus/image"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "version": (list(FSR_VERSIONS),),
                "width": ("INT", {"default": 1024, "min": 8, "max": 16384}),
                "height": ("INT", {"default": 1024, "min": 8, "max": 16384}),
            }
        }

    def upscale(self, image, version, width, height):
        import torch
        import comfy.model_management
        from ruinedfooocus.features.image_processing import amd_fsr

        check = comfy.model_management.throw_exception_if_processing_interrupted
        frames = [
            amd_fsr.upscale(version, image[index : index + 1], width, height, check_cancelled=check)
            for index in range(image.shape[0])
        ]
        return (torch.cat(frames, dim=0),)


class RFVOIDTiledVAE:
    """Give only VOID's two internal encode calls a tiled view of the shared VAE."""

    CATEGORY = "RuinedFooocus/video"
    RETURN_TYPES = ("VAE",)
    FUNCTION = "wrap"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",)}}

    def wrap(self, vae):
        from types import SimpleNamespace

        from nodes import VAEEncodeTiled

        def encode(pixels):
            latent = VAEEncodeTiled().encode(vae, pixels, 320, 64, 16, 4)[0]
            return latent["samples"]

        return (SimpleNamespace(encode=encode),)


def bound_video_vae(prompt):
    """Windows ROCm can page into shared RAM before ComfyUI sees an OOM."""
    from ruinedfooocus.backends.comfy.workflow_templates import reachable_nodes

    kinds = {n["class_type"] for n in prompt.values()}
    seed_video = {"SeedVR2Conditioning", "LoadVideo"} <= kinds
    if not seed_video and "VOIDInpaintConditioning" not in kinds:
        return
    for key, node in list(prompt.items()):
        inputs = node["inputs"]
        if seed_video and node["class_type"] == "VAEDecodeTiled":
            # SeedVR2 keeps its own temporal cache. Bound the spatial workspace.
            size = inputs.get("tile_size")
            if isinstance(size, int) and size > 192:
                branch = {prompt[k]["class_type"] for k in reachable_nodes(prompt, [key])}
                if {"SeedVR2Conditioning", "LoadVideo"} <= branch:
                    inputs["tile_size"] = 192
        if node["class_type"] != "VOIDInpaintConditioning":
            continue
        link = inputs.get("vae")
        if not isinstance(link, list) or len(link) != 2:
            continue
        if prompt.get(link[0], {}).get("class_type") == "RFVOIDTiledVAE":
            continue
        wrapper = f"{key}:void_vae"
        while wrapper in prompt:
            wrapper += "_"
        prompt[wrapper] = {"class_type": "RFVOIDTiledVAE", "inputs": {"vae": link}}
        inputs["vae"] = [wrapper, 0]


NODE_CLASS_MAPPINGS = {"RFAMDFSRUpscale": RFAMDFSRUpscale, "RFVOIDTiledVAE": RFVOIDTiledVAE}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RFAMDFSRUpscale": "AMD FSR upscale (RuinedFooocus)",
    "RFVOIDTiledVAE": "Tiled VOID encoder (RuinedFooocus)",
}


def register(nodes_module):
    """Add RF's nodes to ComfyUI's registry; ComfyUI's own names always win."""
    for name, node in NODE_CLASS_MAPPINGS.items():
        nodes_module.NODE_CLASS_MAPPINGS.setdefault(name, node)
        nodes_module.NODE_DISPLAY_NAME_MAPPINGS.setdefault(name, NODE_DISPLAY_NAME_MAPPINGS[name])
    from ruinedfooocus.backends.comfy.openvino_image import (
        CHECKPOINT_NODE,
        NODE,
        STATIC_NODE,
        VAE_NODE,
        RFOpenVINOImageModel,
    )
    from ruinedfooocus.backends.comfy.openvino_static import (
        RFCheckpointTextVAE,
        RFOpenVINOStatic,
        RFOpenVINOVAEDecode,
    )

    nodes_module.NODE_CLASS_MAPPINGS.setdefault(NODE, RFOpenVINOImageModel)
    nodes_module.NODE_CLASS_MAPPINGS.setdefault(STATIC_NODE, RFOpenVINOStatic)
    nodes_module.NODE_CLASS_MAPPINGS.setdefault(CHECKPOINT_NODE, RFCheckpointTextVAE)
    nodes_module.NODE_CLASS_MAPPINGS.setdefault(VAE_NODE, RFOpenVINOVAEDecode)


def register_gguf(nodes_module):
    """Register ComfyUI-GGUF's loaders, which RF ships beside ComfyUI.

    Bootstrap puts ``repositories/`` on ``sys.path`` and RF imports the checkout as the
    ``molbal_comfyui_gguf`` package, so it never sits in ComfyUI's custom_nodes folder
    and ComfyUI's own loader does not see it. Registering the same module RF already
    imports keeps one copy of its state, and lets templates load ``.gguf`` files.
    Returns the registered node names, or () when the checkout is missing.
    """
    try:
        import molbal_comfyui_gguf.nodes as gguf
    except ImportError:
        return ()
    added = []
    for name, node in gguf.NODE_CLASS_MAPPINGS.items():
        if name not in nodes_module.NODE_CLASS_MAPPINGS:
            nodes_module.NODE_CLASS_MAPPINGS[name] = node
            nodes_module.NODE_DISPLAY_NAME_MAPPINGS.setdefault(name, getattr(node, "TITLE", name))
            added.append(name)
    return tuple(added)
