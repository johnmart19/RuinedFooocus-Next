"""Request-local original/display transport for precision generation results."""

from dataclasses import dataclass, field
import hashlib
import json

from PIL import Image, ImageOps


@dataclass(frozen=True)
class NativeImageOutput:
    original: str
    display: str
    signature: tuple = field(init=False)

    def __post_init__(self):
        from ruinedfooocus.features.models.model_identity import file_signature

        object.__setattr__(self, "signature", tuple(file_signature(self.original)))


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
    if operation in ("moge-depth", "lotus-depth", "pose-map", "marigold-albedo") or kind in (
        "depth-map",
        "detect",
        "normal-map",
        "pose-map",
        "marigold-albedo",
    ):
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


def _display_pixels_digest(path):
    from ruinedfooocus.features.image_processing.native_image_formats import MAX_PIXELS

    with Image.open(path) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("The display image exceeds the preview pixel limit.")
        image = ImageOps.exif_transpose(image).convert("RGBA")
        digest = hashlib.sha256(f"{image.width}x{image.height}:RGBA\0".encode())
        digest.update(image.tobytes())
        return digest.hexdigest()
