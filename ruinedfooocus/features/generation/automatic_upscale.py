"""Optional model-based image enlargement after native VAE decoding."""

from functools import lru_cache
import json
import sys

from ruinedfooocus.core.paths import resource_path

PRESETS = {
    "Off": (None, 1),
    "2× Anime (Futsuu)": ("2x-Futsuu-Anime.pth", 2),
    "2× Anime cleanup (AniScale)": ("2x-AniScale.pth", 2),
    "2× Anime sharp (AnimeSharp V4 Fast)": ("2x-AnimeSharpV4_Fast_RCAN_PU.safetensors", 2),
    "2× General (RealESRGAN)": ("RealESRGAN_x2plus.pth", 2),
    "2× AMD FSR 4": ("amd-fsr:fsr4", 2),
    "2× AMD FSR 3": ("amd-fsr:fsr3", 2),
    "2× AMD FSR 2": ("amd-fsr:fsr2", 2),
    "2× AMD FSR 1": ("amd-fsr:fsr1", 2),
    "4× Anime (RealESRGAN)": ("RealESRGAN_x4plus_anime_6B.pth", 4),
    "4× General (RealESRGAN)": ("RealESRGAN_x4plus.pth", 4),
    "4× UltraSharp": ("4x-UltraSharp.pth", 4),
    "4× AMD FSR 4": ("amd-fsr:fsr4", 4),
    "4× AMD FSR 3": ("amd-fsr:fsr3", 4),
    "4× AMD FSR 2": ("amd-fsr:fsr2", 4),
    "4× AMD FSR 1": ("amd-fsr:fsr1", 4),
}
# Saved selections from the first version remain valid without family guessing.
ALIASES = {"2×": "2× General (RealESRGAN)", "4×": "4× General (RealESRGAN)"}


def file_labels():
    """{file: Create's preset name for it}; a file in two presets keeps the first."""
    labels = {}
    for name, (file, _factor) in PRESETS.items():
        if file and not file.startswith("amd-fsr:"):
            labels.setdefault(file, name)
    return labels


def fsr_version_for(name):
    """Return the AMD FSR version ('fsr4'..'fsr1') for a built-in FSR upscaler target, or None."""
    if not isinstance(name, str) or not name.startswith("amd-fsr:"):
        return None
    version = name.split(":", 1)[1]
    return version if version in ("fsr4", "fsr3", "fsr2", "fsr1") else None


@lru_cache(maxsize=1)
def registered_upscalers():
    """Read only pixel-model facts; never scan weights or qualification records."""
    from ruinedfooocus.features.models.model_registry import load_registry

    registry = load_registry()
    catalogue = {}
    for path in resource_path("model_catalogue").glob("*.json"):
        catalogue.update(json.loads(path.read_text(encoding="utf-8")))
    result = {}
    for key, download in catalogue.items():
        if download.get("path") != "path_upscalers":
            continue
        artifact = registry.annotations_for(key, download)
        if artifact is None or artifact["role"] != "pixel_upscaler":
            continue
        profile = registry.profile(artifact["profile_id"])
        scale = profile.get("native_scale")
        if type(scale) is int and scale > 0:
            result[download["filename"]] = dict(
                native_scale=scale,
                input_channels=profile.get("input_channels"),
                output_channels=profile.get("output_channels"),
                source="registered native model",
            )
    return result


def native_metadata(name, manager=None):
    metadata = registered_upscalers().get(name)
    if metadata is not None:
        return dict(metadata)
    from ruinedfooocus.core.cache_contract import (
        configured_cache_root,
        file_identity,
        read_record,
        record_key,
    )

    manager = manager or getattr(sys.modules.get("ruinedfooocus.app.state"), "path_manager", None)
    if manager is None:
        return None
    path = next(
        (root / name for root in manager.get_model_folders("upscalers") if (root / name).is_file()),
        None,
    )
    if path is None:
        return None
    identity = file_identity(path)
    cache = (
        configured_cache_root(manager)
        / "upscaler-metadata"
        / (record_key("native-upscaler", identity) + ".json")
    )
    value = read_record(cache, "native-upscaler", identity)
    if value is None and path.suffix.lower() == ".safetensors":
        # A file the user added (Autodetect, by hand) that RF never ran: read its
        # weights once on the CPU, as the native loader would, so Hires Fix and
        # Automatic Upscale can offer it. Pickled .pth files wait for a first run.
        value = _inspect_safetensors(path, manager)
    if (
        not isinstance(value, dict)
        or type(value.get("native_scale")) is not int
        or value["native_scale"] < 1
    ):
        return None
    return value


def _inspect_safetensors(path, manager):
    try:
        from safetensors.torch import load_file
        from spandrel import ImageModelDescriptor, ModelLoader

        model = ModelLoader().load_from_state_dict(load_file(str(path), device="cpu"))
    except Exception:
        return None
    if not isinstance(model, ImageModelDescriptor):
        return None
    remember_native_metadata(path, model, manager)
    return {
        "native_scale": int(model.scale),
        "input_channels": int(model.input_channels),
        "output_channels": int(model.output_channels),
        "source": "native model inspection",
    }


def remember_native_metadata(path, model, manager):
    """Publish descriptor facts only after the native loader has inspected weights."""
    from ruinedfooocus.core.cache_contract import (
        configured_cache_root,
        file_identity,
        record_key,
        write_record,
    )

    if any(
        type(getattr(model, key, None)) is not int
        for key in ("scale", "input_channels", "output_channels")
    ):
        return
    identity = file_identity(path)
    value = dict(
        native_scale=int(model.scale),
        input_channels=int(model.input_channels),
        output_channels=int(model.output_channels),
        source="native model inspection",
    )
    cache = (
        configured_cache_root(manager)
        / "upscaler-metadata"
        / (record_key("native-upscaler", identity) + ".json")
    )
    write_record(cache, "native-upscaler", identity, value)


def choices(factor=None, *, advanced=True):
    manager = getattr(sys.modules.get("ruinedfooocus.app.state"), "path_manager", None)
    names = set(registered_upscalers()) | set(getattr(manager, "upscaler_filenames", ()))

    def compatible(name):
        if fsr_version_for(name) is not None:
            return factor in (None, 2)
        metadata = native_metadata(name, manager)
        return (
            metadata is not None
            and metadata.get("input_channels") in (None, 3)
            and (
                metadata["native_scale"] == factor
                if factor is not None
                else advanced or metadata["native_scale"] in (2, 4)
            )
        )

    presets = [
        label
        for label, (name, preset_scale) in PRESETS.items()
        if name is None
        or (
            (factor is None or preset_scale == factor)
            if fsr_version_for(name) is not None
            else compatible(name)
        )
    ]
    preset_models = {model for model, _ in PRESETS.values()}
    return presets + sorted(
        name for name in names if name not in preset_models and compatible(name)
    )


def resolve(selection):
    selection = ALIASES.get(selection, selection) or "Off"
    if selection == "Off":
        return None, 1
    if selection in PRESETS:
        name, preset_scale = PRESETS[selection]
        if fsr_version_for(name) is not None:
            return name, preset_scale
    else:
        name = selection
        if fsr_version_for(name) is not None:
            return name, 2
    metadata = native_metadata(name)
    if metadata is None:
        raise ValueError(
            "Choose a registered upscale model, or inspect the local model in Image tools first."
        )
    if metadata.get("input_channels") not in (None, 3):
        raise ValueError("This native upscaler does not accept RGB images.")
    return name, metadata["native_scale"]


def scale_for(selection):
    return resolve(selection)[1]


def model_for(selection):
    return resolve(selection)[0]


def chat_upscaler(selection=None):
    """The upscaler Chat's upscale tool uses: Create's, else the first installed
    upscale model of the presets (or any installed one). None when none is installed:
    Chat then offers no upscale."""
    if selection and (ALIASES.get(selection, selection)) != "Off":
        return selection
    manager = getattr(sys.modules.get("ruinedfooocus.app.state"), "path_manager", None)
    installed = set(getattr(manager, "upscaler_filenames", ()) or ())
    for label, (name, _scale) in PRESETS.items():
        if name in installed:
            return label
    for name in sorted(installed):
        try:
            resolve(name)
        except ValueError:
            continue
        return name
    return None
