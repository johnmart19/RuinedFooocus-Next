"""Captured local native Style/Redux/PhotoMaker reference conditioning."""

from dataclasses import dataclass
import math
from pathlib import Path

from ruinedfooocus.core.model_formats import SAFETENSORS_SUFFIXES, NATIVE_TORCH_SUFFIXES
from ruinedfooocus.features.models.model_identity import cached_safetensors_header, file_signature

KEY = "_reference_adapter_capture"
FIELDS = (
    "reference_adapter",
    "reference_adapter_model",
    "reference_adapter_vision",
    "reference_adapter_strength",
)
KINDS = ("none", "style", "redux", "photomaker")


def modes_for_family(family):
    from ruinedfooocus.features.models.image_components import ALIASES

    if family == "FluxInpaint":
        return ["none"]
    family = ALIASES.get(family, family)
    return ["none"] + {"BaseModel": ["style"], "SDXL": ["photomaker"], "Flux": ["redux"]}.get(
        family, []
    )


def _shape(header, key):
    value = header.get(key)
    return value.get("shape") if isinstance(value, dict) else None


def compatible_file(mode, role, path):
    path = Path(path)
    if mode not in KINDS[1:] or role not in ("model", "vision"):
        return False
    if mode == "photomaker" and role == "vision":
        return False
    if path.suffix.lower() in NATIVE_TORCH_SUFFIXES:
        # Explicit local selection; native safe-load and strict state validation
        # happen during admitted compute. Browsing never unpickles this file.
        return True
    if path.suffix.lower() not in SAFETENSORS_SUFFIXES:
        return False
    try:
        header = cached_safetensors_header(path)
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(header, dict):
        return False
    if role == "vision":
        width, positions, last = (1152, 729, 26) if mode == "redux" else (1024, 257, 23)
        return (
            _shape(header, "vision_model.embeddings.patch_embedding.weight") == [width, 3, 14, 14]
            and _shape(header, "vision_model.embeddings.position_embedding.weight")
            == [positions, width]
            and _shape(header, f"vision_model.encoder.layers.{last}.layer_norm1.weight") == [width]
        )
    if mode == "redux":
        return _shape(header, "redux_up.weight") == [12288, 1152] and _shape(
            header, "redux_down.weight"
        ) == [4096, 12288]
    if mode == "style":
        return _shape(header, "style_embedding") == [1, 8, 1024] and _shape(header, "proj") == [
            1024,
            768,
        ]
    return (
        _shape(header, "visual_projection.weight") == [768, 1024]
        and _shape(header, "visual_projection_2.weight") == [1280, 1024]
        and _shape(header, "fuse_module.mlp1.fc1.weight") == [2048, 4096]
    )


def local_choices(manager, mode, role):
    if (
        mode not in KINDS[1:]
        or role not in ("model", "vision")
        or (mode == "photomaker" and role == "vision")
    ):
        return []
    category = (
        "clip_vision"
        if role == "vision"
        else "photomaker"
        if mode == "photomaker"
        else "style_models"
    )
    result, names = [], set()
    for root in manager.get_model_folders(category):
        root = Path(root).resolve()
        pending, visited = [root], set()
        while pending:
            folder = pending.pop()
            resolved = folder.resolve()
            if not resolved.is_relative_to(root) or resolved in visited:
                continue
            visited.add(resolved)
            try:
                children = sorted(folder.iterdir())
            except OSError:
                continue
            for path in children:
                if path.is_dir():
                    pending.append(path)
                elif path.is_file() and path.resolve().is_relative_to(root):
                    name = path.relative_to(root).as_posix()
                    # Root priority applies even when a later same-name file is compatible.
                    if name in names:
                        continue
                    names.add(name)
                    if compatible_file(mode, role, path):
                        result.append(name)
    return sorted(result, key=str.casefold)


@dataclass(frozen=True)
class CapturedAdapter:
    mode: str
    checkpoint_signature: tuple
    artifacts: tuple
    strength: float


def _local_artifact(manager, mode, role, name):
    from ruinedfooocus.features.generation.image_preparation import _artifact

    category = (
        "clip_vision"
        if role == "vision"
        else "photomaker"
        if mode == "photomaker"
        else "style_models"
    )
    roots = tuple(Path(root).resolve() for root in manager.get_model_folders(category))
    if not isinstance(name, str) or name not in local_choices(manager, mode, role):
        raise ValueError("Select an installed compatible reference adapter and vision encoder.")
    item = _artifact(manager, "reference_" + role, category, name)
    path = item.request.destination.resolve()
    if item.signature is None or not any(path.is_relative_to(root) for root in roots):
        raise ValueError(
            "The selected reference component changed or is outside configured folders."
        )
    if not compatible_file(mode, role, path):
        raise ValueError("The selected reference component is no longer compatible.")
    return item


def omit_inactive_ui_reference(data, controls):
    """Keep inactive UI choices in the profile, outside the queued request."""
    result = dict(data)
    if (
        "_api_job" not in data
        and data.get("task_type") != "tool_call"
        and (
            str((controls or {}).get("type", "")).lower() not in ("", "none", "img2img")
            or data.get("inpaint_toggle")
        )
    ):
        for key in (*FIELDS, "reference_adapter_image", KEY):
            result.pop(key, None)
    return result


def capture_assets(data, manager, models, controls):
    result = dict(data)
    result.pop(KEY, None)
    mode = result.get("reference_adapter") or "none"
    if mode not in KINDS:
        raise ValueError("Choose a supported reference adapter.")
    if mode == "none":
        return result, ()
    if str((controls or {}).get("type", "")).lower() not in ("", "none", "img2img") or result.get(
        "inpaint_toggle"
    ):
        raise ValueError("Reference adapters support ordinary text-to-image and image-to-image.")
    from PIL import Image

    image = result.get("reference_adapter_image")
    if not isinstance(image, Image.Image):
        raise ValueError("Add the reference adapter's image in Image tools.")
    result["reference_adapter_image"] = image.copy()
    name = result.get("base_model_name")
    checkpoint = models.get_file("checkpoints", name) if models is not None and name else None
    if checkpoint is None:
        raise ValueError("Select an installed checkpoint for the reference adapter.")
    family = models.get_model_base(
        models.get_models_by_path("checkpoints", checkpoint, fetch=False)
    )
    detector = getattr(models, "detect_checkpoint_base", None)
    if callable(detector):
        family = detector(checkpoint) or family
    if mode not in modes_for_family(family):
        raise ValueError(
            "This reference adapter is not compatible with the selected checkpoint family."
        )
    strength = result.get("reference_adapter_strength", 1.0)
    strength = 1.0 if strength is None else strength
    if type(strength) not in (int, float) or not math.isfinite(strength) or not 0 <= strength <= 10:
        raise ValueError("Reference strength must be from zero through ten.")
    if mode == "photomaker" and strength != 1:
        raise ValueError("PhotoMaker uses its native identity encoding without a strength setting.")
    artifacts = [_local_artifact(manager, mode, "model", result.get("reference_adapter_model"))]
    if mode != "photomaker":
        artifacts.append(
            _local_artifact(manager, mode, "vision", result.get("reference_adapter_vision"))
        )
    result[KEY] = CapturedAdapter(
        mode, tuple(file_signature(checkpoint)), tuple(artifacts), float(strength)
    )
    return result, tuple(artifacts)


def replay_values(metadata):
    return {
        "reference_adapter": metadata.get("reference_adapter", "none"),
        "reference_adapter_model": metadata.get("reference_adapter_model", ""),
        "reference_adapter_vision": metadata.get("reference_adapter_vision", ""),
        "reference_adapter_strength": metadata.get("reference_adapter_strength", 1.0),
    }
