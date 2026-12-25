"""Pure request-local component choices at the native image loader boundary."""

from collections.abc import Mapping

from ruinedfooocus.features.models.resource_defaults import RESOURCE_DEFAULTS


def normalize_component_overrides(values, *, any_name=False):
    """Copy explicit choices; a present empty value resets the family recipe.

    ``any_name`` leaves an unknown slot in: the caller knows the checkpoint and refuses it
    with the slots this checkpoint has (`validate_component_slots`)."""
    from ruinedfooocus.features.models.component_slots import is_slot_name

    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise ValueError("Image component choices must be a mapping of slots to local filenames.")
    choices = {}
    for key, value in values.items():
        if not any_name and not is_slot_name(key):
            raise ValueError(f"Unknown image component slot: {key}.")
        if value is not None and not isinstance(value, str):
            raise ValueError(f"Image component {key} must be a local filename or Automatic.")
        choices[key] = value.strip() or None if isinstance(value, str) else None
    return choices


def component_settings(defaults, overrides=None):
    """Keep legacy choices for absent keys without mutating the shared profile."""
    values = {key: value for key, value in defaults.items() if key in RESOURCE_DEFAULTS}
    values.update(normalize_component_overrides(overrides, any_name=True))
    return values


def validate_component_slots(choices, slots):
    """Refuse a choice for a slot this checkpoint does not have, naming those it has.

    A known slot left on Automatic changes nothing, so an older picture that lists one
    can still be made again."""
    slots = tuple(slots)
    for key, value in choices.items():
        if key in slots or (not value and key in RESOURCE_DEFAULTS):
            continue
        raise ValueError(
            f"{key} is not a part of this model. It has: {', '.join(slots)}."
            if slots
            else f"{key} is not a part of this model: "
            "its workflow has no text encoder or VAE to choose."
        )
