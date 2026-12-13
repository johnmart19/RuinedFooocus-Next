"""Captured SDXL base/refiner pairing; the handoff runs in the SDXL ComfyUI template
(`comfy_templates._use_refiner`)."""

from dataclasses import dataclass
import math
from pathlib import Path, PurePosixPath

from ruinedfooocus.features.models.model_identity import file_signature

KEY = "_sdxl_refiner_plan"
FIELDS = ("sdxl_refiner_model", "sdxl_refiner_switch_step", "sdxl_refiner_cfg", "sdxl_refiner_clip")


@dataclass(frozen=True)
class RefinerPlan:
    base_name: str
    model_name: str
    switch_step: int
    steps: int
    cfg: float | None
    clip_name: str | None


def _name(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Select an installed SDXL refiner checkpoint.")
    name = PurePosixPath(value.replace("\\", "/"))
    if name.is_absolute() or ".." in name.parts or ":" in value:
        raise ValueError("Select the refiner from the configured model folders.")
    return name.as_posix()


def settings(data):
    # The worker derives runtime steps from the frozen custom_steps control.
    # Admission runs earlier; only normalized direct callers may lack that key.
    steps, split, cfg = (
        data.get("custom_steps", data.get("steps")),
        data.get("sdxl_refiner_switch_step"),
        data.get("sdxl_refiner_cfg"),
    )
    if type(steps) is not int or not 2 <= steps <= 200:
        raise ValueError("SDXL staging requires 2 through 200 total steps.")
    if split is None or type(split) is int and split == 0:
        # The native example hands off at 20 of 25 steps. Keep the same
        # proportion when the user changes total steps, including short runs.
        split = min(steps - 1, max(1, steps * 4 // 5))
    if type(split) is not int or not 1 <= split < steps:
        raise ValueError("Enter a refiner switch step between one and the total steps minus one.")
    if isinstance(cfg, str):
        try:
            cfg = float(cfg) if cfg.strip() else None
        except ValueError:
            raise ValueError(
                "Enter refiner CFG from zero through 100, or leave it blank."
            ) from None
    if cfg is not None and (
        type(cfg) not in (int, float) or not math.isfinite(cfg) or not 0 <= cfg <= 100
    ):
        raise ValueError("Enter refiner CFG from zero through 100, or leave it blank.")
    return steps, split, None if cfg is None else float(cfg)


def capture_assets(data, manager, models, values=None):
    """Freeze both checkpoints and the refiner's actual encoder before compute."""
    from ruinedfooocus.core.preparation import PreparationRequest
    from ruinedfooocus.features.generation.image_preparation import ImageArtifact, _artifact
    from ruinedfooocus.features.models.component_candidates import validate_inventory
    from ruinedfooocus.features.models.component_profiles import component_inventory
    from ruinedfooocus.features.models.image_components import ALIASES

    result = dict(data)
    supplied = result.pop(KEY, None)
    result.pop("sdxl_refiner_source", None)
    controls = result.get("controlnet") or {}
    if controls.get("type", "").lower() in ("upscale", "rembg", "detect", "segment", "depth-map"):
        return result, ()
    if not result.get("sdxl_refiner_model"):
        return result, ()
    if str(result.get("image_engine", (values or {}).get("image_engine", "auto"))).startswith(
        "sdcpp-"
    ):
        raise ValueError("SDXL base/refiner staging requires the native image engine.")
    steps, split, cfg = settings(result)
    if models is None:
        raise ValueError("Capture the refiner with the installed image-model inventory.")
    base = _name(result.get("base_model_name"))
    name = _name(result["sdxl_refiner_model"])
    paths = [models.get_file("checkpoints", value) for value in (base, name)]
    if any(path is None for path in paths):
        raise FileNotFoundError("Install both selected SDXL checkpoints before submitting staging.")
    if Path(paths[0]).resolve() == Path(paths[1]).resolve():
        raise ValueError("SDXL staging requires separate base and refiner checkpoints.")
    families = [models.detect_checkpoint_base(path) for path in paths]
    if ALIASES.get(families[0], families[0]) != "SDXL" or families[1] != "SDXLRefiner":
        raise ValueError(
            "Pair an ordinary SDXL base checkpoint with a native SDXLRefiner checkpoint."
        )
    if any(Path(path).suffix.casefold() != ".safetensors" for path in paths):
        raise ValueError("SDXL staging currently requires native safetensors checkpoints.")
    overrides = {"clip_g": result.get("sdxl_refiner_clip") or None}
    inventory = component_inventory(paths[1], "SDXLRefiner", values or {}, manager, overrides)
    rows = [row for row in inventory["rows"] if row["key"] == "clip_g"]
    if len(rows) != 1:
        raise ValueError("The SDXL refiner requires its native single CLIP-G encoder.")
    validate_inventory(dict(rows=rows))
    row = rows[0]
    artifacts = [
        _artifact(manager, "sdxl-refiner-base", "checkpoints", base),
        _artifact(manager, "sdxl-refiner-model", "checkpoints", name),
    ]
    clip_name = None
    if row["status"] != "Embedded in checkpoint":
        location = Path(row["location"]).resolve()
        key = row.get("download_key")
        if not location.is_file() and not row.get("download_available"):
            raise FileNotFoundError("Install the refiner's selected CLIP-G encoder before staging.")
        request = (
            manager.preparation_request(key, destination=location)
            if key
            else PreparationRequest("", location)
        )
        clip_name = row["filename"]
        artifacts.append(
            ImageArtifact(
                "sdxl-refiner-clip",
                "clip_g",
                request,
                tuple(file_signature(location)) if location.is_file() else None,
            )
        )
    plan = RefinerPlan(base, name, split, steps, cfg, clip_name)
    if supplied is not None and supplied != plan:
        raise ValueError("The captured SDXL refiner selection changed. Submit the request again.")
    result.update(
        {
            KEY: plan,
            "sdxl_refiner_model": name,
            "sdxl_refiner_clip": clip_name,
            "sdxl_refiner_switch_step": split,
            "sdxl_refiner_cfg": cfg,
        }
    )
    return result, tuple(artifacts)
