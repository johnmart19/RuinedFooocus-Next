"""What a ComfyUI node is doing, in words for the progress bar.

Common node kinds get a plain description ("Loading the model", "Encoding the
prompt", "Decoding the image"); any other node is named by ComfyUI's own display
name ("Remesh Mesh (Narrow-Band DC)"), so a new node is described without RF code.
"""

from __future__ import annotations

# (substring of the class name, description); the first match wins.
_KINDS = (
    ("LoraLoader", "Loading LoRAs"),
    ("CLIPVisionLoader", "Loading the image encoder"),
    ("CLIPLoader", "Loading the text encoder"),
    ("VAELoader", "Loading the VAE"),
    ("UpscaleModelLoader", "Loading the upscaler"),
    ("ControlNetLoader", "Loading the ControlNet"),
    ("CheckpointLoader", "Loading the model"),
    ("UNETLoader", "Loading the model"),
    ("UnetLoaderGGUF", "Loading the model"),
    ("DiffusionModelLoader", "Loading the model"),
    ("LoadImage", "Reading the input"),
    ("LoadAudio", "Reading the input"),
    ("LoadVideo", "Reading the input"),
    ("Load3D", "Reading the input"),
    ("TextGenerate", "Writing the prompt"),
    # These write the whole song, token by token, before it gets its sound: minutes, not a moment.
    ("MiniMaxMusic3TextEncode", "Writing the song"),
    ("GenerateMusic", "Writing the song"),
    ("GenerateABC", "Writing the song"),
    ("RFSongPlan", "Writing the song"),
    ("TextEncode", "Encoding the prompt"),
    ("CLIPVisionEncode", "Reading the input picture"),
    ("VAEEncode", "Encoding the input"),
    ("VAEDecodeAudio", "Decoding the audio"),
    ("VAEDecodeHunyuan3D", "Building the 3D shape"),
    ("VAEDecode", "Decoding"),
    ("RFVideoDecode", "Decoding"),
    ("ImageUpscaleWithModel", "Upscaling"),
    ("LatentUpscale", "Upscaling"),
    ("ImageScale", "Resizing"),
    ("CreateVideo", "Assembling the video"),
    ("SaveVideo", "Saving the video"),
    ("SaveAudio", "Saving the audio"),
    ("SaveGLB", "Saving the 3D model"),
    ("Save3D", "Saving the 3D model"),
    ("SaveImage", "Saving"),
    ("PreviewImage", "Saving"),
    ("Trellis2TextureGuide", "Laying the picture onto the model"),
    ("MoGe", "Finding the camera of the picture"),
    ("VaeDecodeTexture", "Baking textures"),
    ("VaeDecodeS", "Rebuilding the mesh"),  # Trellis2's shape and structure.
    ("Bake", "Baking textures"),
    ("Remesh", "Rebuilding the mesh"),
    ("Decimate", "Simplifying the mesh"),
    ("UnwrapMesh", "Unwrapping UVs"),
    ("RemoveBackground", "Removing the background"),
)

# Nodes that sample; each one is a stage of the progress bar.
SAMPLER_CLASSES = frozenset(
    {"KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced"}
)


# Instant nodes (values, settings, empty latents, previews) the bar does not name.
_QUIET_PREFIXES = ("Primitive", "Empty", "ModelSampling", "Rescale", "Preview", "Get", "Comfy")
_QUIET_PARTS = ("CFG", "Crop", "Math", "Compare", "Switch", "Reroute", "Note", "Override")
_QUIET_NAMES = frozenset(
    {
        *("Float", "Int", "String", "Boolean", "StringConcatenate"),
        *("RandomNoise", "DisableNoise", "KSamplerSelect", "BasicScheduler", "BasicGuider"),
    }
)


def is_quiet(class_type: str) -> bool:
    name = str(class_type or "")
    return (
        name in _QUIET_NAMES
        or name.startswith(_QUIET_PREFIXES)
        or any(part in name for part in _QUIET_PARTS)
    )


def is_sampler(class_type: str) -> bool:
    return class_type in SAMPLER_CLASSES


def describe(class_type: str) -> str:
    """Plain words for a node kind, else ComfyUI's display name, else the class."""
    name = str(class_type or "")
    for part, words in _KINDS:
        if part in name:
            return words
    try:
        import nodes

        display = nodes.NODE_DISPLAY_NAME_MAPPINGS.get(name)
    except Exception:  # ComfyUI not loaded (tests).
        display = None
    return display or name
