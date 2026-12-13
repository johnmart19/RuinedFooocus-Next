"""Validated native hypernetworks on request-local SD attention callbacks."""

from dataclasses import dataclass
import math

from ruinedfooocus.core.model_formats import is_safetensors
from ruinedfooocus.features.models.model_identity import file_signature
from ruinedfooocus.features.image_editing.native_auxiliary_assets import (
    AuxiliaryAsset,
    artifact,
    selected_asset,
)

KEY = "_native_hypernetwork"
FIELDS = ("hypernetwork_model", "hypernetwork_model_signature", "hypernetwork_strength")
RESETS = dict(hypernetwork_model=None, hypernetwork_model_signature=None, hypernetwork_strength=1.0)
ACTIVATIONS = frozenset(
    ("linear", "relu", "leakyrelu", "elu", "swish", "tanh", "sigmoid", "softsign", "mish")
)


@dataclass(frozen=True)
class HypernetworkPlan:
    asset: AuxiliaryAsset
    checkpoint_signature: tuple
    strength: float


def capture_assets(data, manager, models, family):
    from ruinedfooocus.features.image_editing.gligen_layout import FAMILIES
    from ruinedfooocus.features.models.image_components import ALIASES

    result = dict(data)
    previous = result.pop(KEY, None)
    if not result.get("hypernetwork_model"):
        result.pop("hypernetwork_guidance", None)
        return result, ()
    if ALIASES.get(family, family) not in FAMILIES:
        raise ValueError("Hypernetworks require a compatible ordinary native SD image UNet.")
    if str((result.get("controlnet") or {}).get("type", "")).lower() not in (
        "",
        "none",
        "edit",
        "img2img",
        "canny",
        "depth",
        "recolour",
        "sketch",
        "control",
    ):
        raise ValueError("Hypernetworks require native SD generation or an SD image edit tool.")
    strength = result.get("hypernetwork_strength", 1.0)
    if (
        type(strength) not in (int, float)
        or not math.isfinite(strength)
        or not -10 <= strength <= 10
    ):
        raise ValueError("Hypernetwork strength must be a finite number from -10 through 10.")
    asset = selected_asset(
        manager,
        "hypernetwork",
        result["hypernetwork_model"],
        result.get("hypernetwork_model_signature"),
    )
    if is_safetensors(asset.signature[0]):
        raise ValueError(
            "Native hypernetworks require their nested Torch state, not flat safetensors weights."
        )
    checkpoint = models.get_file("checkpoints", result.get("base_model_name"))
    plan = HypernetworkPlan(asset, tuple(file_signature(checkpoint)), float(strength))
    if isinstance(previous, HypernetworkPlan) and (
        previous.asset != asset or previous.checkpoint_signature != plan.checkpoint_signature
    ):
        raise ValueError("The queued hypernetwork sources changed. Submit a new request.")
    result.update(
        {
            KEY: plan,
            "hypernetwork_model": asset.name,
            "hypernetwork_model_signature": list(asset.public_signature),
            "hypernetwork_strength": plan.strength,
        }
    )
    return result, (artifact(asset),)


def offload(owner):
    cached = getattr(owner, "_native_hypernetwork", None)
    if cached is not None:
        cached[1].to(cached[3])
