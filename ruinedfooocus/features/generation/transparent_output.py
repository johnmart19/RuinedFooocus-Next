"""Give a generation that asks for a transparent background real transparency.

A diffusion model cannot emit an alpha channel: asked for a transparent
background it draws a plain backdrop. When the prompt asks for one, the
finished image is cut out with the background-removal model chosen for the
Remove background tool, so the saved file is RGBA.
"""

import logging
import re

PHRASE = re.compile(r"\btransparent[ _]background\b", re.IGNORECASE)


def requested(data):
    """True when a positive prompt of an ordinary generation asks for transparency.

    A prompt batch is a list until the worker runs each entry; any entry counts, so
    the background model is prepared for the whole batch.
    """
    prompt = (data or {}).get("prompt")
    prompts = prompt if isinstance(prompt, (list, tuple)) else (prompt,)
    return any(isinstance(text, str) and PHRASE.search(text) for text in prompts)


def applies(data):
    """True when this request asks for transparency and its output can carry it."""
    if not requested(data):
        return False
    if (data or {}).get("output_format") == "avif":
        # Still AVIF has no alpha; a cut-out would fail the save after sampling.
        return False
    if not data.get("rembg_native_model"):
        return True
    from ruinedfooocus.features.generation.image_preparation import KEY, ImageAssets

    captured = data.get(KEY)
    # Engines that prepare their own assets (stable-diffusion.cpp, Bernini) do not
    # capture the background model; without it the image stays as generated.
    return not isinstance(captured, ImageAssets) or any(
        item.role == "background-removal" for item in captured.artifacts
    )


def model_prompt(text):
    """The prompt the model samples from: a plain backdrop it can draw and we can cut.

    Asked for transparency, models paint an arbitrary scene behind the subject,
    which the cutout then has to guess its way through.
    """
    return PHRASE.sub("simple background, white background", text)


def cut_out(owner, images, data, manager, check_cancelled, report=None):
    """RGBA arrays for `images`; the originals when the background cannot be removed."""
    import numpy as np
    from PIL import Image

    def remove(image):
        if data.get("rembg_native_model"):
            from ruinedfooocus.features.image_processing.native_background import (
                remove_background,
            )

            request = dict(data, rembg_force=True)
            result = remove_background(owner, image, request, manager, check_cancelled)
            # The saved recipe names the model that made the mask.
            for key in ("native_background_source", "rembg_runtime_status"):
                if key in request:
                    data[key] = request[key]
            return result
        from ruinedfooocus.features.image_processing.rembg_pipeline import pipeline

        if getattr(owner, "_transparent_output_onnx", None) is None:
            owner._transparent_output_onnx = pipeline()
        return owner._transparent_output_onnx.remove_background(
            image, force=True, check_cancelled=check_cancelled
        )

    if report is not None:
        report("Removing background ...")
    results = []
    try:
        for image in images:
            check_cancelled()
            array = np.asarray(image)
            if array.ndim != 3 or array.shape[-1] != 3:
                results.append(image)
                continue
            precise = array.dtype != np.uint8
            flat = np.clip(array * 255.0, 0, 255).round().astype(np.uint8) if precise else array
            cut = remove(Image.fromarray(flat, "RGB")).convert("RGBA")
            if precise:
                # Keep the decoder's precision for explicit exports; add only the mask.
                alpha = np.asarray(cut.getchannel("A"), dtype=array.dtype)[..., None] / 255.0
                results.append(np.concatenate((array, alpha.astype(array.dtype)), axis=-1))
            else:
                # Arrays, as the pipelines return them: the worker reads their shape.
                results.append(np.asarray(cut).copy())
    except Exception as error:
        # Stop is an exception too; it must end the run, not keep the image.
        if type(error).__name__ == "InterruptProcessingException":
            raise
        logging.warning("Transparent background was not applied: %s", error)
        if report is not None:
            report("The background was not removed: " + " ".join(str(error).split())[:200])
        return images
    data["transparent_output"] = "background removed after generation"
    return results
