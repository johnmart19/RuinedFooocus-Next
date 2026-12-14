"""Source-local Library editing over the same request capture used by Create."""

import hashlib

import numpy as np
from PIL import Image, ImageOps

from ruinedfooocus.features.gallery.actions import source_path


def editor_source_record(context, *, owner=None, store=None):
    """Resolve a current opaque source before reading pixels or preparing resources."""
    from ruinedfooocus.features.gallery.actions import source_record
    from ruinedfooocus.features.gallery.editor_session import default_store

    if not isinstance(context, dict) or not {"session_id", "revision", "source_id"} <= set(context):
        raise ValueError("Choose the current owned editor image.")
    selected = store or default_store()
    snapshot = selected.snapshot(context["session_id"], owner=owner)
    ref = selected.artifact(
        context["session_id"], context["source_id"], revision=context["revision"], owner=owner
    )
    if ref.kind != "image" or ref.artifact_id != snapshot.current.artifact_id:
        raise ValueError("Choose the current owned editor image.")
    return source_record(ref.path)


def _owned_library_mask(context, *, owner, store):
    from ruinedfooocus.features.gallery.editor_session import default_store

    selected = store or default_store()
    if context.get("mask_id") is None:
        raise ValueError("Adopt an owned selection mask before editor inpainting.")
    source = selected.artifact(
        context["session_id"], context["source_id"], revision=context["revision"], owner=owner
    )
    mask = selected.artifact(
        context["session_id"], context["mask_id"], revision=context["revision"], owner=owner
    )
    if (
        mask.kind != "mask"
        or mask.source_image_id != source.artifact_id
        or mask.source_frame_id != source.frame_id
        or mask.frame.size != source.frame.size
    ):
        raise ValueError("The owned selection mask belongs to another source frame.")
    with Image.open(mask.path) as original:
        selection = ImageOps.exif_transpose(original).convert("L").copy()
    if mask.inverted:
        selection = ImageOps.invert(selection)
    selected.artifact(
        context["session_id"], mask.artifact_id, revision=context["revision"], owner=owner
    )
    layer = Image.new("RGBA", selection.size, (255, 255, 255, 0))
    layer.putalpha(selection)
    return {"layers": [layer]}


def working_source(record):
    """Prepare a private working image from the validated original, never its preview."""
    path = source_path(record)
    image, details = working_image(path)
    source_path(record)
    return image, details


def working_image(path):
    """Decode owned/trusted pixels as sRGB8 for model inputs, without changing files."""
    from io import BytesIO
    from pathlib import Path

    from ruinedfooocus.features.image_processing.native_image_formats import (
        MAX_BYTES,
        MAX_PIXELS,
        convert_color,
        needs_preview,
        read_image,
    )

    path = Path(path)
    if not 0 < path.stat().st_size <= MAX_BYTES:
        raise ValueError("Choose a still image no larger than 512 MiB.")
    if needs_preview(path):
        imported = read_image(path)
        pixels = convert_color(imported.pixels, imported.color_space, "sRGB")
        array = (pixels.clamp(0, 1).numpy() * 255).astype(np.uint8)
        image = Image.fromarray(array[..., 0] if array.shape[-1] == 1 else array)
        image.info.update(getattr(imported, "metadata", {}))
        details = dict(
            original_dtype=str(imported.pixels.dtype),
            original_color_space=imported.color_space,
            conversion="native color conversion from original; image tools use an 8-bit working image",
        )
    else:
        with Image.open(path) as original:
            if (
                getattr(original, "n_frames", 1) != 1
                or not 0 < original.width * original.height <= MAX_PIXELS
            ):
                raise ValueError("Choose a still image for image tools.")
            image = ImageOps.exif_transpose(original).copy()
            pixels = np.asarray(image)
            dtype = str(pixels.dtype)
            if pixels.dtype != np.uint8:
                pixels = convert_color(pixels, "sRGB", "sRGB")
                array = (pixels.clamp(0, 1).numpy() * 255).astype(np.uint8)
                image = Image.fromarray(array[..., 0] if array.shape[-1] == 1 else array)
                image.info.update(original.info)
        details = dict(
            original_dtype=dtype,
            original_color_space="sRGB",
            conversion="none" if dtype == "uint8" else "image tools use an 8-bit working image",
        )
    # Native codecs retain high precision above. Pillow's CMS applies embedded
    # profiles to the final model-input copy; alpha is not a color channel.
    profile = image.info.get("icc_profile")
    if profile is None and path.suffix.lower() in (".png", ".avif"):
        with Image.open(path) as original:
            profile = original.info.get("icc_profile")
    if profile and details["original_color_space"] == "sRGB":
        from PIL import ImageCms

        alpha = (
            image.convert("RGBA").getchannel("A")
            if "A" in image.getbands() or "transparency" in image.info
            else Image.new("L", image.size, 255)
        )
        information = dict(image.info)
        rgb = image.convert("RGB") if image.mode in ("RGBA", "P", "LA") else image
        destination = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
        try:
            source_profile = ImageCms.ImageCmsProfile(BytesIO(profile))
            if source_profile.profile.xcolor_space.strip() == "RGB":
                rgb = rgb.convert("RGB")
            image = ImageCms.profileToProfile(
                rgb, source_profile, destination, outputMode="RGB"
            ).convert("RGBA")
        except (ImageCms.PyCMSError, OSError, TypeError, ValueError, AttributeError) as error:
            raise ValueError(
                "The image's embedded color profile could not be converted to sRGB."
            ) from error
        image.putalpha(alpha)
        image.info.update(information, icc_profile=destination.tobytes())
        details.update(
            original_color_space="embedded ICC",
            conversion="native precision conversion and embedded ICC to sRGB; image tools use an 8-bit working image",
        )
    image = image.convert("RGBA").copy()
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    details.update(
        filename=path.name,
        sha256=digest,
        width=image.width,
        height=image.height,
        working_dtype="uint8",
        working_color_space="sRGB",
    )
    return image, details


def _automatic_adjustment_output(data, original, action):
    """Derive request-local Editor output semantics without changing the format draft."""
    from ruinedfooocus.features.image_processing.native_image_formats import (
        ImportedImage,
        format_settings,
    )

    explicit = data.get("_editor_output_explicit")
    if type(explicit) is not bool:
        return
    choice = format_settings(data)
    pixels = original.pixels if isinstance(original, ImportedImage) else np.asarray(original)
    space = original.color_space if isinstance(original, ImportedImage) else "sRGB"
    if action == "image-mask" and choice["output_format"] in ("png", "exr"):
        scalar_space = "linear" if choice["output_format"] == "exr" else "sRGB"
        if choice["output_color_space"] != scalar_space:
            choice = dict(choice, output_color_space=scalar_space)
            data.update(choice)
            data["image_source"]["output_selection"] = dict(
                policy="scalar Editor mask output without color conversion",
                selected=choice.copy(),
            )
    elif (
        action == "image-transform"
        and (explicit or choice != format_settings())
        and choice["output_color_space"] != space
    ):
        choice = format_settings(dict(choice, output_color_space=space))
        data.update(choice)
        data["image_source"]["output_selection"] = dict(
            policy="Editor transform preserves captured source color space",
            selected=choice.copy(),
        )
    if explicit:
        return
    if choice != format_settings():
        return
    hdr = action == "image-color" and data.get("color_operation") == "sdr-to-hdr"
    if pixels.dtype == np.uint8 and space == "sRGB" and not hdr:
        return
    scalar = action == "image-mask"
    floating = np.issubdtype(pixels.dtype, np.floating) or space != "sRGB" or hdr
    selected = dict(
        output_format="exr" if floating else "png",
        output_bit_depth="32-bit float" if floating else "16-bit",
        output_color_space=("linear" if floating else "sRGB")
        if scalar
        else "HDR"
        if hdr
        else space,
        output_crf=choice["output_crf"],
    )
    data.update(format_settings(selected))
    data["image_source"]["output_selection"] = dict(
        policy="automatic precision-preserving Editor output",
        selected=selected,
    )


def _capture_editor(data, context, operation, *, owner, store):
    if context is None:
        return data
    from ruinedfooocus.features.gallery.editor_session import capture_request

    return capture_request(data, context, operation, owner=owner, store=store)
