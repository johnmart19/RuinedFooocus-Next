"""Finite, explicit still-image handoffs over editor history and native workers.

This module captures one step at a time. It never acquires assets, starts a
worker, completes history, or executes an operation loop.
"""

from dataclasses import dataclass, replace
import json
import math

from ruinedfooocus.features.image_editing.inpaint_utils import (
    OUTPAINT_DEFAULT_FEATHER,
    OUTPAINT_MARGINS,
    OUTPAINT_MAX_FEATHER,
    outpaint_margins,
    outpaint_size,
)

from ruinedfooocus.features.image_editing.mask_handoffs import (
    ResultMaskHandoff,
    inpaint_inputs,
)

KEY = "_image_workflow_step"
EDITOR_KEY = "_editor_operation"
ACTIONS = (
    "remove-background",
    "prompt-edit",
    "inpaint",
    "upscale",
)
SAMPLING = ("prompt-edit", "inpaint")
CANVAS_EXTENSION_FIELDS = {*OUTPAINT_MARGINS, "outpaint_feather"}
SAMPLING_FIELDS = {
    "base_model_name",
    "base_model_hash",
    "image_engine",
    "prompt",
    "negative",
    "loras",
    "style_selection",
    "custom_steps",
    "cfg",
    "sampler_name",
    "scheduler",
    "clip_skip",
    "seed",
    "image_component_overrides",
    "native_edit_recipe",
    "moss_image_edit_format",
}
ACTION_FIELDS = {
    "remove-background": {"rembg_native_model", "rembg_force"},
    "prompt-edit": SAMPLING_FIELDS | {"denoise"},
    "inpaint": SAMPLING_FIELDS | CANVAS_EXTENSION_FIELDS | {"inpaint_denoise", "inpaint_mask_grow"},
    "upscale": {"upscaler"},
}
COMMON_FIELDS = {"target_width", "target_height", "image_resize_mode", "alpha_policy"}


def _json(value):
    """Own bounded JSON data, rejecting images, non-finite values and mutable aliases."""
    try:
        raw = json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ValueError("Image workflow settings must be bounded finite JSON values.") from error
    if len(raw) > 65536:
        raise ValueError("Image workflow settings exceed the 64 KiB limit.")
    return raw


def _integer(value, label, minimum=1, maximum=32768):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{label} must be a whole number from {minimum} through {maximum}.")
    return value


def _fraction(value, label, *, zero=False):
    if (
        type(value) not in (float, int)
        or not math.isfinite(value)
        or not (0 <= value <= 1 if zero else 0 < value <= 1)
    ):
        raise ValueError(
            f"{label} must be a finite value {'from zero' if zero else 'above zero'} through one."
        )
    return float(value)


@dataclass(frozen=True)
class WorkflowStep:
    ticket: object
    action: str
    parameters_json: str
    mask: ResultMaskHandoff | None = None

    @property
    def parameters(self):
        return json.loads(self.parameters_json)


def _parameters(action, parameters, source):
    if not isinstance(parameters, dict) or set(parameters) - (
        ACTION_FIELDS[action] | COMMON_FIELDS
    ):
        raise ValueError("Use only settings owned by this image workflow step.")
    values = json.loads(_json(parameters))
    width = _integer(values.setdefault("target_width", source.frame.width), "Target width")
    height = _integer(values.setdefault("target_height", source.frame.height), "Target height")
    if width * height > 64 * 1024 * 1024:
        raise ValueError("The output target exceeds the 64-megapixel limit.")
    mode = values.setdefault("image_resize_mode", "preserve")
    if mode not in ("preserve", "pad", "crop"):
        raise ValueError("Choose an explicit preserve, pad or crop image frame.")
    alpha = values.setdefault("alpha_policy", "preserve")
    if alpha not in ("preserve", "native", "flatten-black"):
        raise ValueError("Choose preserve, native or explicit flatten-black alpha handling.")
    if (
        action in ("inpaint", "prompt-edit")
        and mode == "preserve"
        and (width, height)
        != (
            source.frame.width,
            source.frame.height,
        )
    ):
        raise ValueError("Choose explicit pad or crop when changing an edit's image frame.")
    if action == "remove-background" and (width, height) != (
        source.frame.width,
        source.frame.height,
    ):
        raise ValueError("Background removal does not resize its image.")
    if action == "prompt-edit":
        values["denoise"] = _fraction(values.get("denoise", 0.3), "Denoise")
    if action == "inpaint":
        values["inpaint_denoise"] = _fraction(values.get("inpaint_denoise", 1.0), "Inpaint denoise")
        values["inpaint_mask_grow"] = _integer(
            values.get("inpaint_mask_grow", 20), "Mask expansion", 0, 128
        )
    if action == "remove-background" and type(values.setdefault("rembg_force", False)) is not bool:
        raise ValueError("Force background removal must be true or false.")
    if action in SAMPLING:
        for key in ("prompt", "negative"):
            value = values.setdefault(key, "")
            if not isinstance(value, str) or len(value) > 16384:
                raise ValueError("Prompts and negatives must be bounded literal text.")
        values.setdefault("loras", [])
    if action == "upscale" and (
        not isinstance(values.get("upscaler"), str) or not values["upscaler"].strip()
    ):
        raise ValueError("Select a currently compatible native pixel upscaler.")
    if action == "upscale" and not {"target_width", "target_height"} <= set(parameters):
        raise ValueError("Capture both exact output target dimensions for the upscale step.")
    return values


def capture_step(
    store,
    session_id,
    revision,
    action,
    parameters,
    *,
    owner,
    mask=None,
    effective_plan=None,
    family=None,
):
    """Validate identities and freeze one step before worker capture/preparation."""
    if action not in ACTIONS:
        raise ValueError("Choose a supported still-image workflow step.")
    snapshot = store.snapshot(session_id, owner=owner)
    if snapshot.revision != revision:
        raise ValueError("The image workflow revision changed. Refresh the current image.")
    values = _parameters(action, parameters, snapshot.current)
    if action == "prompt-edit":
        captured_family = (effective_plan or {}).get("family")
        if family and captured_family and family != captured_family:
            raise ValueError("The selected edit family differs from the captured image plan.")
        values["edit_family"] = captured_family or family or ""
        if values.get("base_model_name") and not values["edit_family"]:
            raise ValueError(
                "Resolve the selected checkpoint's current image family before editing."
            )
    if action == "inpaint":
        margins = outpaint_margins(values)
        if any(margins):
            if mask is not None or family == "QwenImage21":
                raise ValueError("Canvas extension needs a compatible model and no selection mask.")
            values.update(zip(OUTPAINT_MARGINS, margins, strict=True))
            values["outpaint_feather"] = _integer(
                values.get("outpaint_feather", OUTPAINT_DEFAULT_FEATHER),
                "Canvas edge blending",
                0,
                OUTPAINT_MAX_FEATHER,
            )
            values["target_width"], values["target_height"] = outpaint_size(
                snapshot.current.frame.size, margins
            )
        elif not isinstance(mask, ResultMaskHandoff) or (
            mask.session_id,
            mask.revision,
            mask.source_id,
        ) != (session_id, revision, snapshot.current.artifact_id):
            raise ValueError("Use the selection mask captured for this current image revision.")
        else:
            inpaint_inputs(store, mask, owner=owner)
    elif mask is not None:
        raise ValueError("A result selection mask belongs only to the inpaint step.")
    metadata = dict(values)
    if mask is not None:
        metadata["result_mask"] = mask.metadata()
    ticket = store.capture(
        session_id,
        revision,
        action,
        metadata,
        source_id=snapshot.current.artifact_id,
        mask_id=mask.mask_id if mask is not None else None,
        effective_plan=effective_plan,
        owner=owner,
    )
    return WorkflowStep(ticket, action, _json(values), mask)


def _image(store, ticket, ref, owner, *, details=False):
    from ruinedfooocus.features.gallery.editing_workflow import working_image

    store.validate(ticket, owner=owner)
    image, information = working_image(ref.path)
    if image.size != ref.frame.size:
        raise ValueError("The prepared working image differs from its captured source frame.")
    store.validate(ticket, owner=owner)
    return (image, information) if details else image


def worker_request(step, store, *, owner):
    """Translate to existing worker fields; the caller owns capture/preparation/queue."""
    store.validate(step.ticket, owner=owner)
    values = step.parameters
    source, information = _image(store, step.ticket, step.ticket.source, owner, details=True)
    data = {key: value for key, value in values.items() if key in SAMPLING_FIELDS}
    data.update(
        task_type="process",
        image_number=1,
        generate_forever=False,
        input_image=source,
        main_view=None,
        inpaint_view=None,
        inpaint_toggle=False,
        automatic_upscale="Off",
        automatic_upscale_target="Generated image",
        hires_enabled=False,
        aspect_ratios_selection="Custom...",
        custom_width=values["target_width"],
        custom_height=values["target_height"],
        image_resize_mode=values["image_resize_mode"],
        controlnet={},
        image_source=information,
    )
    if values["alpha_policy"] == "flatten-black":
        from PIL import Image

        flat = Image.new("RGBA", source.size, (0, 0, 0, 255))
        flat.alpha_composite(source)
        data["input_image"] = source = flat.convert("RGB")
    if step.action == "remove-background":
        data.update(
            controlnet=dict(type="rembg", force=values["rembg_force"]),
            rembg_force=values["rembg_force"],
            rembg_native_model=values.get("rembg_native_model"),
        )
    elif step.action == "prompt-edit":
        from ruinedfooocus.features.models.image_components import edit_control

        data["controlnet"] = edit_control(
            values["edit_family"],
            values.get("base_model_name", ""),
            values.get("moss_image_edit_format", "Disabled"),
            denoise=values["denoise"],
        )
    elif step.action == "inpaint":
        if step.mask is None:
            data.update(main_view=source, input_image=None, inpaint_toggle=True)
        else:
            data.update(inpaint_inputs(store, step.mask, owner=owner))
        if values["alpha_policy"] == "flatten-black":
            data["main_view"] = source
        data.update({key: values.get(key, 0) for key in OUTPAINT_MARGINS})
        data["outpaint_feather"] = values.get("outpaint_feather", OUTPAINT_DEFAULT_FEATHER)
        data.update(
            inpaint_denoise=values["inpaint_denoise"],
            inpaint_mask_grow=values["inpaint_mask_grow"],
        )
    elif step.action == "upscale":
        data.update(
            controlnet=dict(type="upscale", upscaler=values["upscaler"]),
            automatic_upscale=values["upscaler"],
            automatic_upscale_target="Input image only",
            size_mode="target",
            resolution_auto=False,
        )
    if step.action not in SAMPLING:
        # Pure processing must not borrow an image's inherited diffusion settings.
        data.update(prompt="", negative="", loras=[], style_selection=[])
    data.update({KEY: step, EDITOR_KEY: step.ticket})
    store.validate(step.ticket, owner=owner)
    return data


def bind_effective_plan(data, plan, *, store=None, owner=None):
    """Bind the worker's final capture before preparation, superseding the draft ticket."""
    step = data.get(KEY)
    if step is None:
        return data
    if not isinstance(step, WorkflowStep) or data.get(EDITOR_KEY) != step.ticket:
        raise ValueError("Bind the final plan only to its matching image workflow ticket.")
    if store is None:
        from ruinedfooocus.features.gallery.editor_session import default_store

        store = default_store()
    store.validate(step.ticket, owner=owner)
    metadata = plan.metadata() if hasattr(plan, "metadata") else plan
    metadata = json.loads(_json(metadata))
    if step.action == "prompt-edit" and metadata is not None:
        family = metadata.get("family")
        if family and step.parameters["edit_family"] != family:
            raise ValueError(
                "The final image plan changed the captured edit family. Recapture the edit."
            )
    if step.ticket.effective_plan == metadata:
        return data
    ticket = store.bind_effective_plan(step.ticket, metadata, owner=owner)
    return dict(data, **{KEY: replace(step, ticket=ticket), EDITOR_KEY: ticket})


def execution_metadata(step, result_size, *, actual=None):
    """Record deliberate geometry/alpha policies alongside actual worker metadata."""
    values = step.parameters
    target = (values["target_width"], values["target_height"])
    if tuple(result_size) != target:
        raise ValueError(
            "The completed workflow output frame differs from its exact captured target."
        )
    result = json.loads(_json(actual or {}))
    if step.action not in SAMPLING:
        for key in (
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "seed",
            "prompt",
            "negative",
            "loras",
        ):
            result.pop(key, None)
        result["kind"] = "processing"
    result["workflow_action"] = step.action
    result["geometry"] = dict(
        policy=(
            "outpaint"
            if step.action == "inpaint" and step.mask is None
            else "exact-native-upscale-uniform-fit-pad"
            if step.action == "upscale"
            else values["image_resize_mode"]
        ),
        source=list(step.ticket.source.frame.size),
        result=list(result_size),
    )
    result["alpha_policy"] = (
        "native foreground alpha multiplied by mask"
        if step.action == "remove-background"
        else values["alpha_policy"]
    )
    source = step.ticket.source
    if source.frame.dtype != "uint8" or source.frame.color_space != "sRGB":
        result["working_images"] = [
            dict(
                image_id=source.artifact_id,
                original_dtype=source.frame.dtype,
                original_color_space=source.frame.color_space,
                working_dtype="uint8",
                working_color_space="sRGB",
            )
        ]
        result["precision_conversion"] = (
            "automatic request-local 8-bit sRGB working images; original artifacts retained"
        )
    return result


def _fit_edit_frame(step, result):
    """A prompt edit keeps its source's frame. A ComfyUI edit template may choose its
    own output size (Krea 2's style-reference edit makes about 1 MP from a 2048 px
    source): such a result is resampled to the frame when the aspect matches; any
    other size stays as made and the frame check refuses it."""
    from PIL import Image
    import numpy as np

    if step.action != "prompt-edit":
        return result
    target = (step.parameters["target_width"], step.parameters["target_height"])
    image = result if isinstance(result, Image.Image) else None
    if image is None:
        array = np.asarray(result)
        if array.ndim != 3 or array.dtype != np.uint8:
            return result
        size = (array.shape[1], array.shape[0])
    else:
        size = image.size
    if size == target or abs(size[0] / size[1] - target[0] / target[1]) > 0.02:
        return result
    resized = (image or Image.fromarray(array)).resize(target, Image.Resampling.LANCZOS)
    print(f"[Editor] Edit output {size[0]}x{size[1]} resampled to its frame {target}")
    return resized if image is not None else np.asarray(resized)


def finish_pixels(step, store, result, *, owner):
    """Retain source alpha for an unchanged edit frame before ordinary file output."""
    from PIL import Image
    import numpy as np

    store.validate(step.ticket, owner=owner)
    result = _fit_edit_frame(step, result)
    if isinstance(result, Image.Image):
        result_size = result.size
        has_alpha = "A" in result.getbands() or "transparency" in result.info
    else:
        array = np.asarray(result)
        if array.ndim != 3 or array.shape[-1] not in (3, 4) or not np.isfinite(array).all():
            raise ValueError("The image workflow returned invalid still-image pixels.")
        result_size = (array.shape[1], array.shape[0])
        has_alpha = array.shape[-1] == 4
    execution_metadata(step, result_size)
    if (
        step.action not in ("prompt-edit", "inpaint")
        or step.parameters["alpha_policy"] != "preserve"
        or has_alpha
    ):
        return result
    source = _image(store, step.ticket, step.ticket.source, owner)
    if source.getchannel("A").getextrema() == (255, 255):
        return result
    target = (step.parameters["target_width"], step.parameters["target_height"])
    if target != source.size:
        from ruinedfooocus.features.image_editing.image_geometry import prepare_reference

        pixels, plan = prepare_reference(
            source, target, step.parameters["image_resize_mode"], multiple=1, preserve_alpha=True
        )
        alpha = pixels[0, ..., 3].numpy()
        expected = (plan["width"], plan["height"])
    else:
        alpha = np.array(source.getchannel("A"), dtype=np.float32) / 255
        expected = source.size
    if isinstance(result, Image.Image):
        if result.size != expected:
            raise ValueError(
                "The completed edit frame differs from the captured source-alpha frame."
            )
        output = result.convert("RGBA").copy()
        output.putalpha(Image.fromarray((alpha * 255).round().astype(np.uint8)))
    else:
        value = np.asarray(result)
        if (
            value.ndim != 3
            or value.shape[-1] not in (3, 4)
            or tuple(value.shape[:2]) != (expected[1], expected[0])
            or not np.isfinite(value).all()
        ):
            raise ValueError("The completed edit has no valid captured source-alpha frame.")
        channel = alpha.astype(value.dtype)
        if np.issubdtype(value.dtype, np.integer):
            channel = (alpha * np.iinfo(value.dtype).max).round().astype(value.dtype)
        output = np.concatenate((value[..., :3], channel[..., None]), axis=-1)
    store.validate(step.ticket, owner=owner)
    return output


def finish_worker_output(data, result, *, store=None, owner=None):
    """Typed pre-save hook for the existing worker; unrelated jobs pass through."""
    step = data.get(KEY)
    if step is None:
        return result
    if not isinstance(step, WorkflowStep) or data.get(EDITOR_KEY) != step.ticket:
        raise ValueError("The image workflow output has no matching owned editor ticket.")
    if store is None:
        from ruinedfooocus.features.gallery.editor_session import default_store

        store = default_store()
    return finish_pixels(step, store, result, owner=owner)
