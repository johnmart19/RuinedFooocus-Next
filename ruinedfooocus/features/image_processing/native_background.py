"""Local BiRefNet removal through the pinned native loader and mask node."""

from pathlib import Path

from ruinedfooocus.features.models.model_identity import cached_safetensors_header, file_signature
from ruinedfooocus.core.model_folders import model_folders


def validate_model(path):
    if Path(path).suffix.lower() not in (".safetensors", ".sft"):
        raise ValueError(
            "Native background removal currently requires BiRefNet safetensors weights."
        )
    header = cached_safetensors_header(path)
    if "bb.layers.1.blocks.0.attn.relative_position_index" in header:
        return "BiRefNet"
    if "decoder.pyramid_necks.0.weight" in header:
        return "BiRefNet v2"
    raise ValueError("The selected local file does not have a native BiRefNet contract.")


def local_models(manager):
    choices = {}
    for root in model_folders(manager.paths, "background_removal", manager.get_abspath):
        if root.is_dir():
            for path in sorted(root.iterdir()):
                if not path.is_file() or path.suffix.lower() not in (".safetensors", ".sft"):
                    continue
                try:
                    validate_model(path)
                except (OSError, ValueError):
                    continue
                choices.setdefault(path.name, str(path.resolve()))
    return choices


def clear_model(owner):
    cached = getattr(owner, "_native_background", None)
    if cached is not None:
        from comfy.model_management import unload_model_and_clones

        unload_model_and_clones(cached[1].patcher)
        owner._native_background = None


def keep_painted(image, whole, painted, look, check_cancelled=lambda: None):
    """The cutout of what is painted, and of nothing else.

    ``whole``: the subject found in the whole picture; ``look(part)`` finds it in a part. On a
    banner the tool kept two phones and dropped the girl beside them: looked at alone, each
    painted place shows its own subject, with clean edges however roughly it is painted."""
    import numpy as np
    from PIL import Image, ImageFilter
    from scipy import ndimage

    size = image.size
    marked = np.asarray(painted.convert("L").resize(size)) > 127
    # Strokes that nearly touch are one place.
    labels, count = ndimage.label(
        ndimage.binary_dilation(marked, iterations=max(2, max(size) // 250))
    )
    found = np.asarray(whole, dtype=np.float32) / 255
    result = np.zeros(marked.shape, np.float32)
    for index in range(1, min(count, 12) + 1):
        check_cancelled()
        place = marked & (labels == index)
        rows, columns = np.nonzero(place)
        if len(rows) < 25:
            continue
        left, top = columns.min(), rows.min()
        right, bottom = columns.max() + 1, rows.max() + 1
        across, down = int((right - left) * 0.12) + 16, int((bottom - top) * 0.12) + 16
        box = (
            max(0, int(left) - across),
            max(0, int(top) - down),
            min(size[0], int(right) + across),
            min(size[1], int(bottom) + down),
        )
        close = np.zeros(marked.shape, np.float32)
        close[box[1] : box[3], box[0] : box[2]] = (
            np.asarray(look(image.crop(box)), dtype=np.float32) / 255
        )
        subject = np.maximum(close, found)
        if subject[place].mean() < 0.25:
            subject = np.ones_like(subject)  # Nothing stands out there: as it was painted.
            reach = 1
        else:
            reach = max(6, round(0.03 * max(right - left, bottom - top)))
        near = Image.fromarray(
            (ndimage.binary_dilation(place, iterations=reach) * 255).astype(np.uint8)
        ).filter(ImageFilter.GaussianBlur(max(1, reach / 3)))
        result = np.maximum(result, subject * (np.asarray(near, dtype=np.float32) / 255))
    if not result.any():
        return whole
    return Image.fromarray((result * 255).round().astype(np.uint8))


def remove_background(owner, image, data, manager, check_cancelled):
    import numpy as np
    import torch
    from PIL import Image, ImageOps, ImageChops
    from comfy.bg_removal_model import load
    from comfy.model_management import get_torch_device
    from comfy_extras.nodes_bg_removal import RemoveBackground
    from ruinedfooocus.app import state
    from ruinedfooocus.features.generation.image_preparation import prepared_asset

    image = ImageOps.exif_transpose(image).convert("RGBA")
    if not data.get("rembg_force", False) and image.getextrema()[3][0] < 255:
        return image
    check_cancelled()
    name = data["rembg_native_model"]
    with prepared_asset(data, "background-removal", name, manager, "background_removal") as path:
        architecture = validate_model(path)
        signature = file_signature(path)
        values = getattr(getattr(state, "settings", None), "default_settings", {})
        # The pinned loader treats BiRefNet like a text encoder. Use the active
        # image device unless the operator selects CPU for background removal.
        image_device = (
            torch.device("cpu") if values.get("rembg_backend") == "cpu" else get_torch_device()
        )
        cached = getattr(owner, "_native_background", None)
        if cached is None or cached[0] != signature or cached[1].load_device != image_device:
            clear_model(owner)
            model = load(str(path))
            if model is None:
                raise ValueError(
                    "The native loader did not recognize this background-removal model."
                )
            model.load_device = image_device
            model.patcher.load_device = image_device
            owner._native_background = (signature, model)
        model = owner._native_background[1]

        def look(picture):
            pixels = np.asarray(picture.convert("RGB"), dtype=np.float32) / 255.0
            check_cancelled()
            with torch.inference_mode():
                mask = RemoveBackground.execute(model, torch.from_numpy(pixels)[None,])[0]
            check_cancelled()
            shape = (1, picture.height, picture.width)
            if tuple(mask.shape) != shape or not torch.isfinite(mask).all():
                raise ValueError("The native background model returned an invalid foreground mask.")
            return Image.fromarray(
                (mask[0].detach().cpu().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
            )

        alpha = look(image)
        if data.get("rembg_keep"):
            with Image.open(data["rembg_keep"]) as painted:
                alpha = keep_painted(image, alpha, painted, look, check_cancelled)
        image.putalpha(ImageChops.multiply(image.getchannel("A"), alpha))
        if file_signature(path) != signature:
            raise ValueError("The background-removal model changed. Submit the image again.")
        data["native_background_source"] = dict(
            name=Path(name).name,
            size=signature[1],
            native=architecture,
            device=str(model.load_device),
        )
        data["rembg_runtime_status"] = f"Native {architecture}: {model.load_device}"
    return image
