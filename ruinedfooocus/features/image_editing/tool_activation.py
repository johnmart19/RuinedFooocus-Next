"""Atomic installed-tool handoffs, without model loads or profile writes."""


def activation_values(kind, resource=None, *, presets, custom, features=None):
    """Return one preset/type/resource transaction for Hub and Library callers."""
    from ruinedfooocus.features.image_processing.image_composition import handles
    from ruinedfooocus.features.image_processing.still_image_utilities import (
        ADJUSTMENT_KINDS,
        ADJUSTMENT_LABEL,
    )

    if kind in ADJUSTMENT_KINDS:
        if resource is not None or ADJUSTMENT_LABEL not in presets:
            raise ValueError("Choose the built-in adjustment without a model resource.")
        return dict(
            cn_selection=ADJUSTMENT_LABEL,
            cn_type=kind.capitalize(),
            automatic_upscale_target="Generated image",
        )

    if kind not in (
        "img2img",
        "edit",
        "upscale",
        "rembg",
        "depth-map",
        "detect",
        "segment",
        "restore-seedvr2",
        "wevisone-detect",
        "wevisone-matte",
    ) and not handles(kind):
        raise ValueError("This image tool has no supported activation route.")
    if features is not None and kind == "edit" and not features.get("native_edit"):
        raise ValueError("This image tool is not supported by the selected checkpoint.")
    selection = next(
        (
            name
            for name, options in presets.items()
            if options.get("type") == kind
            and name != "Image to image (preserve details)"
            and kind != "upscale"
        ),
        None,
    )
    native_utility = kind in (
        "depth-map",
        "detect",
        "segment",
        "restore-seedvr2",
        "wevisone-detect",
        "wevisone-matte",
    ) or handles(kind)
    if native_utility and selection is None:
        raise ValueError("This image tool has no saved activation route.")
    values = dict(
        cn_selection=selection or custom,
        cn_type=kind.capitalize(),
        automatic_upscale_target="Generated image",
    )
    if native_utility:
        # Standalone utility presets are intentionally absent from custom type choices.
        values.pop("cn_type")
    if resource is not None:
        expected = {
            "upscale": "cn_upscale",
            "rembg": "rembg_native_model",
            "depth-map": "native_vision_model",
            "detect": "native_vision_model",
            "segment": "native_vision_model",
            "restore-seedvr2": "seedvr2_model",
            "wevisone-detect": "wevisone_model",
            "wevisone-matte": "wevisone_model",
        }.get(kind)
        if resource.get("kind") != kind or resource.get("resource") != expected:
            raise ValueError("The selected resource does not support this image tool.")
        values[expected] = resource["value"]
    return values
