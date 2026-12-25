"""Frozen still-image utility contracts (face landmarks). Depth, pose and albedo
estimation run as ComfyUI's own workflows."""

from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

from ruinedfooocus.features.models.model_identity import file_signature

KINDS = ("face-landmarks",)
LABELS = {"face-landmarks": "Face landmarks"}
KEY = "_depth_utility_request"
FACE_OUTPUT_DEFAULTS = dict(
    face_output="overlay",
    face_mask_regions="all",
    face_mask_face_oval=True,
    face_mask_lips=False,
    face_mask_left_eye=False,
    face_mask_right_eye=False,
    face_mask_irises=False,
)
DEFAULTS = {
    **FACE_OUTPUT_DEFAULTS,
    "image_utility_model": "",
    "face_detector_variant": "short",
    "face_max_count": 1,
    "face_min_confidence": 0.5,
}
FIELDS = tuple(DEFAULTS)


@dataclass(frozen=True)
class UtilityFile:
    field: str
    role: str
    category: str
    name: str
    path: Path
    signature: tuple | None


@dataclass(frozen=True)
class UtilityRequest:
    kind: str
    size: tuple[int, int]
    rgba: bytes
    files: tuple[UtilityFile, ...]
    parameters: tuple[tuple[str, object], ...]


def is_utility(kind):
    return str(kind).lower() in KINDS


def kind_from(data):
    controls = data.get("controlnet")
    return str(controls.get("type", "")).lower() if isinstance(controls, dict) else ""


def output_metadata(data):
    """Utility provenance contains no local paths or fictitious sampling recipe."""
    from copy import deepcopy

    source = deepcopy(data["image_utility_source"])
    result = {
        "software": "RuinedFooocus",
        "prompt": "",
        "negative": "",
        "controlnet": {"type": source["operation"]},
        "width": source["width"],
        "height": source["height"],
        "image_utility_source": source,
    }
    result.update(dict(data[KEY].parameters))
    return result


def _module(kind):
    from importlib import import_module

    suffix = {"face-landmarks": "face"}[kind]
    return import_module(f"ruinedfooocus.features.image_processing.utility_{suffix}")


def runnable(manager, kind):
    """Whether every component of ``kind`` has a default: an installed file or one
    registered to download on first use. Never loads a model or uses the network."""
    from ruinedfooocus.features.image_processing.utility_defaults import default_components

    try:
        values = default_components(manager, kind, {})
        return all(values.get(field) for field, *_ in _module(kind).COMPONENTS)
    except (OSError, ValueError, ImportError):
        return False


def roots(manager, categories):
    return tuple(
        dict.fromkeys(
            Path(root).resolve()
            for category in categories
            for root in manager.get_model_folders(category)
        )
    )


def selected_file(manager, value, categories):
    """Select an existing safe tensor below an explicit configured model root."""
    if not isinstance(value, str) or not value.strip() or len(value) > 1024:
        raise ValueError("Choose each required installed component in Image tools.")
    supplied = Path(value)
    if ".." in supplied.parts:
        raise ValueError("Choose a component inside its configured model folders.")
    for root in roots(manager, categories):
        path = (supplied if supplied.is_absolute() else root / supplied).resolve()
        if path.is_file() and path.is_relative_to(root):
            if path.suffix.lower() not in (".safetensors", ".sft"):
                raise ValueError("This utility requires safe tensor components.")
            return path, path.relative_to(root).as_posix()
    raise ValueError("The selected utility component is not installed in its configured folders.")


def installed_files(folders):
    """(root, path) of every file below the model folders; links leading outside are skipped."""
    for root in dict.fromkeys(Path(folder).resolve() for folder in folders):
        pending, visited = [root], set()
        while pending:
            folder = pending.pop()
            try:
                resolved = folder.resolve()
                if not resolved.is_relative_to(root) or resolved in visited:
                    continue
                visited.add(resolved)
                children = sorted(folder.iterdir())
            except OSError:
                continue
            for path in children:
                if path.is_dir():
                    pending.append(path)
                elif path.is_file() and path.resolve().is_relative_to(root):
                    yield root, path


def installed_models(folders, validate):
    """(name below its folder, file, what ``validate`` says it is) of the safe tensor files
    that ``validate`` accepts. Only headers are read."""
    seen = set()
    for root, path in installed_files(folders):
        file = path.resolve()
        if path.suffix.lower() not in (".safetensors", ".sft") or file in seen:
            continue
        seen.add(file)
        try:
            found = validate(file)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        yield path.relative_to(root).as_posix(), file, found


def component_choices(manager, kind, field, *, locale=None):
    """Passive installed headers and registered first-use choices; no network or model load."""
    if kind not in KINDS:
        return []
    spec = next((item for item in _module(kind).COMPONENTS if item[0] == field), None)
    if spec is None:
        return []
    _, _, categories, validate = spec
    choices = [
        (name, str(file))
        for name, file, _ in installed_models(roots(manager, categories), validate)
    ]
    if kind == "face-landmarks" and field == "image_utility_model":
        key = "detection/mediapipe_face_fp32.safetensors"
        entry = getattr(manager, "DOWNLOADABLE_FILES", {}).get(key)
        if entry is not None:
            try:
                request = manager.preparation_request(key)
                destination = Path(request.destination).resolve()
                if not destination.exists():
                    from ruinedfooocus.core.translation_manager import localize

                    choices.append(
                        (
                            localize(
                                "Download on first use: {name}", locale, name=destination.name
                            ),
                            str(destination),
                        )
                    )
            except (OSError, ValueError):
                pass
    return sorted(choices, key=lambda row: row[0].casefold())


def capture_assets(data, manager, models=None):
    from PIL import Image, ImageOps
    from ruinedfooocus.features.generation.image_preparation import selected_image_artifact

    kind = kind_from(data)
    if kind not in KINDS:
        raise ValueError("Choose a supported still-image utility.")
    source = data.get("input_image")
    if (
        not isinstance(source, Image.Image)
        or min(source.size) < 1
        or source.width * source.height > 16777216
    ):
        raise ValueError("Add one source image of at most 16 megapixels in Image tools.")
    if (
        data.get("inpaint_toggle")
        or data.get("model_recipe_path")
        or data.get("reference_adapter") not in (None, "", "none")
    ):
        raise ValueError(
            "Turn off inpainting, generation recipes and reference adapters for this utility."
        )
    image = ImageOps.exif_transpose(source).convert("RGBA").copy()
    from ruinedfooocus.features.image_processing.utility_defaults import default_components

    result = default_components(manager, kind, data)
    result.update(input_image=image, controlnet={"type": kind})
    module = _module(kind)
    parameters = module.parameters(result)
    files, artifacts = [], []
    for field, role, categories, validate in module.COMPONENTS:
        identities = {"face-landmarker": ("FaceLandmarker",)}.get(role, ())
        item = selected_image_artifact(
            manager,
            result.get(field),
            role,
            categories,
            identities=identities,
            source_roles=("image_utility_model",),
        )
        path, signature = item.request.destination, item.signature
        name = next(
            path.relative_to(root).as_posix()
            for root in roots(manager, categories)
            if path.is_relative_to(root)
        )
        if signature is not None:
            validate(path)
            if signature != tuple(file_signature(path)):
                raise ValueError("A utility component changed during capture. Select it again.")
        result[field] = str(path)
        files.append(UtilityFile(field, role, categories[0], name, path, signature))
        artifacts.append(replace(item, name=str(path)))
    result.update(parameters)
    result[KEY] = UtilityRequest(
        kind, image.size, image.tobytes(), tuple(files), tuple(parameters.items())
    )
    result.pop("image_utility_source", None)
    return result, tuple(artifacts)


def validate_prepared(data):
    """Complete deferred role/source checks and freeze acquired file identities."""
    request = data.get(KEY)
    if not isinstance(request, UtilityRequest):
        raise ValueError("The utility request was not captured before preparation.")
    module, files = _module(request.kind), []
    for item in request.files:
        before = tuple(file_signature(item.path))
        if item.signature is not None and before != item.signature:
            raise ValueError("A utility component changed after submission. Select it again.")
        validate = next(spec[3] for spec in module.COMPONENTS if spec[0] == item.field)
        validate(item.path)
        if before != tuple(file_signature(item.path)):
            raise ValueError("A utility component changed during preparation. Select it again.")
        files.append(replace(item, signature=before))
    return dict(data, **{KEY: replace(request, files=tuple(files))})


def worker_data(data):
    from ruinedfooocus.features.image_processing.native_vision import (
        worker_data as shared_worker_data,
    )

    result = shared_worker_data(dict(data, native_vision_model=data["image_utility_model"]))
    result.pop("native_vision_model", None)
    return result


def native_call(check_cancelled, function, *args, **kwargs):
    check_cancelled()
    value = function(*args, **kwargs)
    check_cancelled()
    return value


def cached_model(owner, request, loader, check_cancelled, *, source_identity=()):
    """Keep native patchers on the shared image lane, keyed by all file identities."""
    identity = (request.kind, tuple(item.signature for item in request.files))
    if source_identity:
        identity += (tuple(source_identity),)
    cached = getattr(owner, "_depth_utility_cache", None)
    if cached is None or cached[0] != identity:
        check_cancelled()
        clear_model(owner)
        loaded, patchers = loader()
        try:
            check_cancelled()
        except BaseException:
            from comfy.model_management import unload_model_and_clones

            for patcher in patchers:
                unload_model_and_clones(patcher)
            raise
        cached = owner._depth_utility_cache = (identity, loaded, tuple(patchers))
    return cached[1]


def clear_model(owner):
    from comfy.model_management import unload_model_and_clones

    cached = getattr(owner, "_depth_utility_cache", None)
    if cached is not None:
        owner._depth_utility_cache = None
        for patcher in cached[2]:
            unload_model_and_clones(patcher)


def process(owner, data, manager, check_cancelled):
    import numpy as np
    import torch
    from PIL import Image
    from ruinedfooocus.features.generation.image_preparation import prepared_asset
    from ruinedfooocus.features.image_processing.native_image_formats import advanced_output

    request = data.get(KEY)
    data.pop("image_utility_source", None)
    kind = kind_from(data)
    if not isinstance(request, UtilityRequest) or request.kind != kind:
        raise ValueError("The utility request was not captured before compute. Submit it again.")
    image = Image.frombytes("RGBA", request.size, request.rgba)
    pixels = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255)[None]
    check_cancelled()
    with ExitStack() as leases:
        for item in request.files:
            name = str(item.path)
            path = leases.enter_context(
                prepared_asset(data, item.role, name, manager, item.category)
            )
            if path.resolve() != item.path or tuple(file_signature(path)) != item.signature:
                raise ValueError("A utility component changed. Submit the image again.")
        with torch.inference_mode():
            output, details = _module(kind).render(
                owner, request, pixels, data, manager, check_cancelled
            )
        check_cancelled()
        if tuple(output.shape) != tuple(pixels.shape) or not torch.isfinite(output).all():
            raise ValueError("The native utility returned invalid image dimensions or values.")
        for item in request.files:
            if tuple(file_signature(item.path)) != item.signature:
                raise ValueError(
                    "A utility component changed during processing. Submit the image again."
                )
        precision = output[0].detach().float().cpu().numpy().copy()
        # Maps and overlays retain source coverage. Native estimators consume RGB only.
        precision = np.concatenate(
            (precision, np.asarray(image.getchannel("A"), dtype=np.float32)[..., None] / 255),
            axis=-1,
        )
        data["image_utility_source"] = {
            "operation": kind,
            "components": [
                {"role": item.role, "name": item.path.name, "size": item.signature[1]}
                for item in request.files
            ],
            "width": image.width,
            "height": image.height,
            "alpha": "source",
            **dict(request.parameters),
            **details,
        }
        if advanced_output(data):
            return [precision]
        result = Image.fromarray((np.clip(precision, 0, 1) * 255).round().astype(np.uint8), "RGBA")
        return [result]
