"""Whether a LoRA fits a model, read from the files with ComfyUI's own LoRA key map.

A LoRA fits a model when its layers are that model's layers. ComfyUI's
``model_lora_keys_unet`` names every layer a LoRA can patch, in every trainer's
spelling; the model is built on PyTorch's meta device from the checkpoint's header, so
no weights are read. That map alone is not enough: with dynamic VRAM, and for quantized
files, ComfyUI creates a layer's weight only when it loads, and the map then misses it.
So the checkpoint's own layer names count too. Where a LoRA only patches a text encoder,
the base model it declares (Civitai, or its training metadata) decides.
"""

import functools
import re
from pathlib import Path

from ruinedfooocus.core.remembered import remembered
from ruinedfooocus.features.models.model_identity import file_signature

FITS, NO, UNKNOWN = "fits", "no", "unknown"
# Share of a LoRA's diffusion-model layers that must exist in the model.
THRESHOLD = 0.5

_SUFFIX = re.compile(
    # Every part ComfyUI's comfy/weight_adapter reads: a part left on counts as a layer of
    # its own, and a LoKr stored in several parts was called unfitting for its own model.
    r"\.(lora_up|lora_down|lora_A|lora_B|lora\.up|lora\.down|lora_linear_layer\.up|"
    r"lora_linear_layer\.down|lora_mid|alpha|diff|diff_b|dora_scale|hada_w[12]_[ab]|hada_t[12]|"
    r"lokr_w[12](_[ab])?|lokr_t2|[ab][12](?=\.weight$)|oft_blocks|rescale|w_norm|b_norm|"
    r"on_input|reshape_weight|weight|bias|set_weight)(\.default)?(\.weight)?$"
)
_TEXT_ENCODER = ("lora_te", "text_encoders.", "te_", "text_encoder", "te1_", "te2_")
_PREFIXES = (
    "base_model.model.",
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "lora_unet_",
    "net.",
)


def _header(path):
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    return cached_safetensors_header(Path(path))


def lora_targets(header):
    """(diffusion-model layer names, text-encoder layer names) a LoRA patches."""
    names = {_SUFFIX.sub("", key) for key in header if key != "__metadata__"}
    text = {name for name in names if name.startswith(_TEXT_ENCODER)}
    return names - text, text


def _signature(path):
    stat = Path(path).stat()
    return str(Path(path)), stat.st_size, stat.st_mtime_ns


@functools.lru_cache(maxsize=16)
def _key_map(signature):
    """ComfyUI's LoRA key map for a checkpoint, or None when ComfyUI cannot build it."""
    import torch

    import comfy.lora
    import comfy.model_detection

    header = _header(signature[0])
    state = {
        key: torch.empty(value["shape"], dtype=torch.float16, device="meta")
        for key, value in header.items()
        if key != "__metadata__" and isinstance(value, dict) and "shape" in value
    }
    prefix = comfy.model_detection.unet_prefix_from_state_dict(state)
    if not any(key.startswith(prefix) for key in state):
        prefix = ""  # A file with only the diffusion model, as ComfyUI's loader reads it.
    config = comfy.model_detection.model_config_from_unet(state, prefix)
    if config is None:
        return None
    with torch.device("meta"):
        model = config.get_model({})
    return frozenset(comfy.lora.model_lora_keys_unet(model, {}))


@functools.lru_cache(maxsize=16)
def _layer_names(signature):
    """The checkpoint's own layer names, in the spellings LoRAs use."""
    names = set()
    for key in _header(signature[0]):
        base = re.sub(r"\.(weight|bias|scale_weight|weight_scale|input_scale)$", "", key)
        for prefix in _PREFIXES:
            if base.startswith(prefix):
                base = base[len(prefix) :]
                break
        names.update((base, base.replace(".", "_")))
    return frozenset(names)


def _strip(name):
    for prefix in _PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


@remembered("lora base")
def _trained_base(*signature):
    """The base model names a LoRA's training tool wrote into it. Kept: the Models page
    asks for every LoRA each time, and reading a header takes milliseconds."""
    trained = _header(signature[0]).get("__metadata__") or {}
    return [trained.get("ss_base_model_version"), trained.get("modelspec.architecture")]


def lora_family(path, metadata=None):
    """The ComfyUI model class a LoRA declares it was made for, or None."""
    from ruinedfooocus.features.models.popular_models import supported_family

    # Civitai's base model, then the family RF's own model info gives it.
    candidates = [(metadata or {}).get("baseModel"), (metadata or {}).get("family")]
    try:
        candidates += _trained_base(*file_signature(path))
    except Exception:
        pass
    for value in candidates:
        if isinstance(value, str) and value.strip():
            name = re.sub(r"(?i)^(sdxl_base_v1-0|sdxl.*)$", "SDXL 1.0", value.split("/")[0])
            family = supported_family(name)
            if family:
                return family
    return None


def layer_fit(checkpoint_path, lora_path):
    """Whether a LoRA's layers are the checkpoint's own, from the two file headers
    only (no ComfyUI import): what the Model Library uses for a LoRA that names no
    base model, such as Qwen-Image-Edit-Lightning."""
    try:
        unet, _text = lora_targets(_header(lora_path))
        if not unet:
            return False
        layers = _layer_names(_signature(checkpoint_path))
    except Exception:
        return False
    return sum(1 for name in unet if _strip(name) in layers) / len(unet) >= THRESHOLD


def fit(checkpoint_path, lora_path, *, checkpoint_class=None, lora_metadata=None):
    """FITS, NO or UNKNOWN for one LoRA on one checkpoint."""
    try:
        unet, _text = lora_targets(_header(lora_path))
    except Exception:
        return UNKNOWN
    if unet:
        try:
            signature = _signature(checkpoint_path)
            try:
                keys = _key_map(signature)
            except ImportError:
                keys = None  # Outside the app ComfyUI is not importable: layer names.
            layers = _layer_names(signature)
            found = sum(1 for name in unet if name in (keys or ()) or _strip(name) in layers)
            share = found / len(unet)
            return FITS if share >= THRESHOLD else NO
        except Exception:
            pass
    family = lora_family(lora_path, lora_metadata)
    if family and checkpoint_class:
        from ruinedfooocus.features.models.popular_models import made_for

        return FITS if made_for(family, checkpoint_class) else NO
    return UNKNOWN
