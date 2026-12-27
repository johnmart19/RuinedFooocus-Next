"""Admit image and video models; reject media RF does not run, without loading weights.

A ComfyUI model class is admitted when RF can run one of its official templates
(``comfy_templates.media_inputs`` for video). The fixed lists below are the fallback
while ComfyUI is not loaded yet.
"""

from pathlib import Path
from ruinedfooocus.core.remembered import remembered


_RETIRED_FAMILIES = frozenset(
    """GenmoMochi LTXV LTXAV LTXV2 MiniMaxH3 StableAudio3 StableAudio ACEStep
    ACEStep15 MiniMaxMusic3 YuE2 Stable_Zero123 SV3D_u SV3D_p Hunyuan3Dv2mini
    Hunyuan3Dv2 Hunyuan3Dv2_1 TripoSplat Trellis2 Direct3DV3 HunyuanVideo HunyuanVideo15
    HunyuanVideo15_SR_Distilled HunyuanVideoSkyreelsI2V HunyuanVideoI2V CosmosT2V
    CosmosI2V CosmosI2VPredict2 WAN22_T2V WAN21_CausalAR_T2V WAN21_FunControl2V
    WAN21_Vace WAN21_Camera WAN22_Camera WAN22_S2V WAN21_HuMo WAN22_Animate
    WAN_Animate2 WAN21_FlowRVS WAN21_SCAIL WAN21_SCAIL2 WAN22_RelayVSR
    WAN22_WanDancer Kandinsky5 CogVideoX_Inpaint CogVideoX_I2V CogVideoX_T2V
    SVD_img2vid WAN21_T2V WAN21_I2V PAN2""".split()
)
# RF's names for video models found by tensor signature (``unsupported_tensor_family``):
# the file's ComfyUI class decides (``runs_media``) once the detector is loaded.
_VIDEO_LABELS = frozenset(
    {"Wan Video", "Wan 2.2 5B", "RelayVSR", "Hunyuan Video", "LTXV 2.3", "LTXV 2.5"}
)
_RETIRED_IDS = ("video/", "audio/", "music/", "speech/", "3d/", "mesh/", "splat/")
_RETIRED_OPERATIONS = frozenset(
    ("video", "audio", "music", "speech", "3d", "mesh", "splat", "text-to-video", "image-to-video")
)
# Media RF does not open yet; videos are Library results (``core.media_files``).
_RETIRED_SUFFIXES = frozenset(
    (
        ".avi",
        ".wav",
        ".mp3",
        ".flac",
        ".ogg",
        ".glb",
        ".gltf",
        ".obj",
        ".ply",
        ".stl",
    )
)
MESSAGE = "RuinedFooocus makes images and videos and runs local Chat; this media operation is unavailable."
# Image families without a ComfyUI template (official or RF's own), for when ComfyUI's
# data is not loaded yet; once it is, the class map decides (`without_template`).
_NO_TEMPLATE_FAMILIES = frozenset(
    """Stable_Cascade_C StableCascade_C Stable_Cascade_B StableCascade_B SD21UnclipL
    SD21UnclipH SD21UNCLIP SD15_instructpix2pix SDXL_instructpix2pix AuraFlow PixArt
    PixArtAlpha PixArtSigma HunyuanDiT HunyuanDiT1 HunyuanImage21 HunyuanImage21Refiner
    CosmosPredict2 CosmosT2IPredict2 ZImagePixelSpace PiD""".split()
)
NO_TEMPLATE_MESSAGE = "This model family has no ComfyUI template, so RuinedFooocus does not run it."


def without_template(family):
    """True for a ComfyUI model class with no workflow RF can run: no official
    template and none of RF's own (`resources/comfy_templates`). Decided from the
    class map, so a model gains support as soon as a template for its class exists;
    the fixed list only answers while ComfyUI is not loaded."""
    classes = _comfy_classes()
    if classes is None:
        # ComfyUI not loaded yet (first-run setup): the fixed list, else decide later.
        return family in _NO_TEMPLATE_FAMILIES
    known, runnable = classes
    if family in runnable:
        return False
    return family in known or family in _NO_TEMPLATE_FAMILIES


_CLASSES = {"at": -1e9, "value": None}


@remembered("classes")
def _supported_classes():
    from comfy import supported_models

    return sorted({model.__name__ for model in supported_models.models})


def _comfy_classes():
    """(ComfyUI's model classes, those with an image workflow), re-read each minute."""
    import time

    now = time.monotonic()
    if now - _CLASSES["at"] < 60:
        return _CLASSES["value"]
    try:
        from ruinedfooocus.backends.comfy import template_classes

        value = (
            set(_supported_classes()),
            {row.get("class") for row in template_classes.load().values()},
        )
    except Exception:
        value = None
    _CLASSES.update(at=now, value=value)
    return value


# ComfyUI workflow tags for media RF does not produce.
_NON_IMAGE_TAGS = frozenset(
    (
        "Video",
        "Text to Video",
        "Image to Video",
        "Video to Video",
        "Video Edit",
        "FLF2V",
        "Lip Sync",
        "Reference to Video",
        "Motion Control",
        "Frame Interpolation",
        "3D",
        "Image to 3D",
        "Text to Music",
        "Text to Speech",
        "Audio",
        "Speech",
    )
)
_MEDIA = {"at": -1e9, "value": frozenset()}


def non_image_family(family):
    """True for a ComfyUI model class whose every official workflow makes video, 3D,
    music or speech. Read from ComfyUI's template data, so new media models are
    recognised as soon as ComfyUI ships their workflows."""
    import time

    now = time.monotonic()
    if now - _MEDIA["at"] >= 60:
        try:
            from ruinedfooocus.backends.comfy import template_classes
            from ruinedfooocus.features.generation.comfy_templates import template_index

            index, by_class = template_index(), {}
            for template, row in template_classes.load().items():
                tags = set((index.get(template) or {}).get("tags") or ())
                by_class.setdefault(row.get("class"), []).append(bool(tags & _NON_IMAGE_TAGS))
            value = frozenset(c for c, flags in by_class.items() if flags and all(flags))
        except Exception:
            value = _MEDIA["value"]
        _MEDIA.update(at=now, value=value)
    return family in _MEDIA["value"]


_RUNS_MEDIA = {"at": -1e9, "value": {}}


def runs_media(family):
    """True for a ComfyUI model class RF runs a video template for. Read from
    ComfyUI's templates, re-read each minute; empty until ComfyUI is loaded."""
    import time

    if not family:
        return False
    now = time.monotonic()
    if now - _RUNS_MEDIA["at"] >= 60:
        _RUNS_MEDIA.update(at=now, value={})
    # Per family: converting every workflow would slow a cold start for uninstalled classes.
    answers = _RUNS_MEDIA["value"]
    if family not in answers:
        try:
            from ruinedfooocus.backends.comfy import template_classes
            from ruinedfooocus.features.generation.comfy_templates import media_inputs

            answers[family] = any(
                media_inputs(template) is not None
                for template, row in template_classes.load().items()
                if row.get("class") == family
            )
        except Exception:
            return False
    return answers[family]


def retired_family(family):
    excluded = family in _RETIRED_FAMILIES or non_image_family(family) or without_template(family)
    return excluded and not runs_media(family)


def require_image_family(family):
    if runs_media(family):
        return
    if family in _RETIRED_FAMILIES or non_image_family(family):
        raise ValueError(MESSAGE)
    if without_template(family):
        raise ValueError(NO_TEMPLATE_MESSAGE)


def admitted_native_family(family):
    """Native registrations need a real RF image consumer before admission."""
    from ruinedfooocus.features.models.image_components import known_architecture
    from ruinedfooocus.features.models.utility_models import IMAGE_UTILITY_CLASSES

    return (
        (not retired_family(family) and known_architecture(family))
        or family in IMAGE_UTILITY_CLASSES
        or runs_media(family)
    )


def require_image_operation(data):
    """Admit a still-image request before an input loader or model download."""
    for key in ("operation", "task_type", "media", "output_type"):
        if str(data.get(key, "")).casefold() in _RETIRED_OPERATIONS:
            raise ValueError(MESSAGE)
    name = str(data.get("model", "")).replace("\\", "/")
    if name.casefold().startswith(_RETIRED_IDS):
        raise ValueError(MESSAGE)


def require_image_path(path):
    if Path(path).suffix.casefold() in _RETIRED_SUFFIXES:
        raise ValueError(MESSAGE)


def unsupported_tensor_family(tensors):
    """Positive retired signatures only; shared image architectures stay distinct."""
    for prefix in ("", "model.diffusion_model.", "diffusion_model."):

        def has(key, prefix=prefix):
            return prefix + key in tensors

        def shape(key, prefix=prefix):
            return tensors.get(prefix + key, {}).get("shape", [])

        if has("head.modulation") and has("patch_embedding.weight"):
            # The RelayVSR upscaler is a Wan 2.2 5B with an input for the small video.
            if any(name.startswith(prefix + "lq_proj_in.") for name in tensors):
                return "RelayVSR"
            return "Wan 2.2 5B" if shape("head.head.weight")[:1] == [192] else "Wan Video"
        if has("txt_in.individual_token_refiner.blocks.0.norm1.weight"):
            projection = shape("img_in.proj.weight")
            if (
                any(name.startswith(prefix + "vector_in.") for name in tensors)
                or (
                    len(projection) == 5
                    and projection[1] in (32, 33)
                    and projection[2:] != [1, 1, 1]
                )
                or shape("vision_in.proj.0.weight")[:1] == [1152]
            ):
                return "Hunyuan Video"
        if has("video_patch_proj.weight") and has("audio_patch_proj.weight"):
            return "MiniMaxH3"
        if has("adaln_single.emb.timestep_embedder.linear_1.bias") and not has(
            "pos_embed.proj.bias"
        ):
            return "LTXV"
    return None


def require_image_checkpoint(path, family=None):
    """Inspect safe headers; never infer an execution backend from a filename."""
    require_image_family(family)
    path = Path(path)
    require_image_path(path)
    from ruinedfooocus.core.model_formats import is_safetensors

    architecture = None
    if is_safetensors(path):
        from ruinedfooocus.features.models.model_identity import cached_safetensors_header

        tensors = cached_safetensors_header(path)
    elif path.suffix.lower() == ".gguf":
        from ruinedfooocus.features.models.gguf_metadata import read_gguf_header

        tensors, architecture = read_gguf_header(path)
    else:
        return
    # Native classification is metadata-only, and is available after app startup.
    from ruinedfooocus.features.models.model_architecture import native_detector_ready

    details = None
    if native_detector_ready():
        from ruinedfooocus.features.models.model_architecture import inspect_tensor_model

        details = inspect_tensor_model(tensors)
        if details and runs_media(details["architecture"]):
            return  # A video model with an official template RF runs.
    signature = unsupported_tensor_family(tensors)
    if (architecture in ("wan", "ltxv", "minimax_h3") or signature in _VIDEO_LABELS) and not (
        details and runs_media(details["architecture"])
    ):
        raise ValueError(MESSAGE)
    require_image_family(signature)
    if native_detector_ready():
        if details and not admitted_native_family(details["architecture"]):
            raise ValueError(MESSAGE)
        if architecture == "hyvid" and (
            not details
            or details["architecture"] not in ("HunyuanImage21", "HunyuanImage21Refiner")
        ):
            raise ValueError(MESSAGE)
    elif architecture == "hyvid":
        raise ValueError(MESSAGE)
