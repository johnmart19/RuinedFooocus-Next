"""What a result file is for: a picture, a mask, a guide or a preview."""

import json


def output_role(metadata):
    """Classify Latest/editor publication semantics; never hide or delete outputs."""
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except (TypeError, ValueError):
            metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    data = {str(key).lower(): value for key, value in metadata.items()}
    utility = data.get("image_utility_source") or {}
    if not isinstance(utility, dict):
        utility = {}
    operation = utility.get("operation", "") if isinstance(utility, dict) else ""
    control = data.get("controlnet") or {}
    kind = control.get("type", "") if isinstance(control, dict) else ""
    if operation == "wevisone-matte":
        return (
            "image"
            if utility.get("output") == "cutout"
            else "mask"
            if utility.get("output") == "mask"
            else "guide"
        )
    if operation == "wevisone-detect":
        return "guide"
    if str(data.get("data", "")).lower() in ("preview grid", "preview", "placeholder"):
        return "preview"
    if kind in ("depth-map", "detect", "normal-map"):
        return "guide"
    if kind == "segment" and data.get("segment_output", "cutout") == "cutout":
        return "image"
    if operation == "face-landmarks" and utility.get("mask_role") != "inpaint-selection":
        return "guide"
    if (
        operation in ("image-mask", "face-landmarks")
        or utility.get("mask_role")
        or kind in ("segment", "segmentation", "mask")
    ):
        return "mask"
    if data.get("native_vision_source"):
        return "guide"
    if data.get("output_role") in ("mask", "guide", "helper", "preview", "placeholder"):
        return data["output_role"]
    return "image"
