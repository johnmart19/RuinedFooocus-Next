import threading
import math
import time
import pathlib
from pathlib import Path
import traceback
from concurrent.futures import CancelledError
from functools import wraps
from contextlib import contextmanager
from ruinedfooocus.core.task_errors import describe_error

import json
import ruinedfooocus.app.state as shared
import random

from ruinedfooocus.features.prompting.prompt_processing import (
    process_metadata,
    process_prompt,
    parse_loras,
)
from ruinedfooocus.features.image_editing.shift_attention import shift_attention
from ruinedfooocus.features.models.lora_names import merge_loras

from PIL import Image
from PIL.PngImagePlugin import PngInfo
from ruinedfooocus.core.util import (
    generate_temp_filename,
    TimeIt,
    get_checkpoint_hashes,
    get_lora_hashes,
)
import ruinedfooocus.features.image_editing.controlnet as control_tools
import comfy.model_management as model_management
from ruinedfooocus.app.state import settings
from ruinedfooocus.app.resource_lifecycle import (
    registry,
    current_job,
    job_scope,
    service_scope,
    cleanup_interrupt,
)


class _PipelineDispatcher:
    """The pipeline dispatcher, loaded on first use.

    Every pipeline imports this worker for progress and cancellation. Importing the
    dispatcher here would tie the worker and all pipelines into one import cycle.
    The interface loads the dispatcher at startup; other callers load it with their
    first job.
    """

    def __getattr__(self, name):
        import ruinedfooocus.features.generation.pipelines as dispatcher

        return getattr(dispatcher, name)


pipelines = _PipelineDispatcher()

task_lock = threading.Lock()
api_jobs = {}
_active_job = None
_startup_preloaded = False


# Image-pipeline settings that an audio.cpp run does not use.
AUDIOCPP_UNUSED_SETTINGS = (
    "steps",
    "cfg",
    "width",
    "height",
    "sampler_name",
    "scheduler",
    "loras",
    "start_step",
    "denoise",
    "clip_skip",
    "image_component_overrides",
    "sampling_defaults_source",
    "clip_layer_source",
    "control_recipe",
    "style_provenance",
)


def _image_progress(gen_data, index, step, steps, total_steps, image_number):
    """Share of this batch done, moving forward through a Hires fix pass too.

    With Hires fix each image has two passes with their own step counts; the
    first fills the first half of the image's share and the Hires pass the rest.
    """
    # The workflow reports its own step count, which need not match RF's Steps.
    total = total_steps or steps
    sampler, samplers = gen_data.get("_sampler_stage") or (0, 0)
    if samplers > 1:
        # A graph with several samplers (Wan 2.2's high and low noise, a 3D model's
        # shape then texture): each fills its share of the image's bar.
        done = (max(sampler, 1) - 1 + min(step / max(total, 1), 1)) / samplers
        return (index + done) / max(image_number, 1)
    if gen_data.get("_progress_hires"):
        within = 0.5 + 0.5 * min(step / max(total, 1), 1)
    elif gen_data.get("hires_enabled"):
        within = 0.5 * min(step / max(total, 1), 1)
    else:
        within = min(step / max(total, 1), 1)
    return (index + within) / max(image_number, 1)


def _pixel_size(image):
    """Width and height of a pipeline output: a PIL image, an array or a video."""
    from ruinedfooocus.core.media_files import MediaResult

    if isinstance(image, MediaResult):
        return int(image.info.get("width") or 0), int(image.info.get("height") or 0)
    if isinstance(image, Image.Image):
        return image.size
    return int(image.shape[1]), int(image.shape[0])


def pause_processing(task_id, *, owner=None, paused=True):
    """Pause (or resume) a running job at its next sampling step."""
    return registry.pause(task_id, owner=owner, paused=paused)


def interrupt_processing(task_id=None, *, owner=None):
    """Cancel only this authenticated UI session's selected/latest job. False for a
    job that is unknown, pruned, finished or another session's."""
    try:
        if not registry.cancel(task_id, owner=owner):
            return False
    except (ValueError, PermissionError):
        return False
    with registry.condition:
        item = _active_job
        if item is not None and item.cancelled.is_set() and item.state.get("native_active"):
            item.state["native_interrupt"] = True
            model_management.interrupt_current_processing(True)
    return True


def cancel_owner(owner_prefix):
    """Called with server-authenticated login identity during logout."""
    return registry.cancel_owner(owner_prefix)


def check_interrupt(gen_data):
    job = gen_data.get("_api_job")
    item = gen_data.get("_job") or current_job()
    # A paused job waits here, at its next step, with its models still loaded;
    # resuming or cancelling ends the wait.
    if item is not None:
        item.wait_while_paused()
    if (item is not None and item.cancelled.is_set()) or (
        job is not None and job.cancelled.is_set()
    ):
        raise model_management.InterruptProcessingException()
    if item is not None and item.state.get("native_active"):
        model_management.throw_exception_if_processing_interrupted()


def _publish_output(event):
    add_result(*event)


def validate_editor_data(data, *, start=False):
    if data.get("_editor_operation") is None:
        return None
    from ruinedfooocus.features.gallery.editor_session import validate_request

    ticket = validate_request(data, start=start)
    item = data.get("_job") or current_job()
    if item is not None:
        item.state["_editor_request"] = {"_editor_operation": ticket}
    return ticket


def _source_has_opaque_alpha(source):
    """An all-opaque channel carries no transparency for an RGB utility to lose."""
    from PIL import Image

    from ruinedfooocus.features.image_processing.native_image_formats import (
        needs_preview,
        read_image,
    )

    if needs_preview(source.path):
        import numpy as np

        pixels = read_image(source.path).pixels
        if pixels.ndim != 3 or pixels.shape[-1] != 4:
            return False
        maximum = 1.0 if pixels.dtype.kind == "f" else np.iinfo(pixels.dtype).max
        return bool(np.all(pixels[..., 3] == maximum))
    with Image.open(source.path) as image:
        return image.convert("RGBA").getchannel("A").getextrema() == (255, 255)


def stage_editor_result(data, result):
    """Retain scalar publication evidence, never another in-memory image history."""
    ticket = data.get("_editor_operation")
    if ticket is None:
        return
    from ruinedfooocus.features.gallery.editor_session import describe_frame
    from ruinedfooocus.features.image_processing.native_image_formats import image_metadata

    check_interrupt(data)
    validate_editor_data(data)
    if ticket.operation == "segment":
        from pathlib import Path

        from ruinedfooocus.features.gallery.editor_session import default_store
        from ruinedfooocus.features.generation.image_output_batches import validate_artifacts

        validate_artifacts(data, result)
        item = data.get("_job") or current_job()
        if item is None:
            raise RuntimeError("Editor segmentation publication requires its owned worker job.")
        if item.state.get("_editor_publication") is not None:
            raise ValueError("Only one editor mutation is allowed per worker job.")
        output = data.get("segment_output", "cutout")
        if output not in ("mask", "cutout"):
            raise ValueError("Choose native segmentation mask or cutout output.")
        paths = [str(getattr(value, "original", value)) for value in result]
        results = default_store().capture_derived_results(ticket, paths, owner=item.owner)
        execution = dict(
            kind="processing",
            operation="segment",
            output_count=len(results),
            native_vision_source=dict(requested_model=Path(data["native_vision_model"]).name),
        )
        if paths:
            metadata = image_metadata(paths[0]).get("parameters", {})
            metadata = json.loads(metadata) if isinstance(metadata, str) else metadata
            execution["native_vision_source"].update(metadata.get("native_vision_source") or {})
        if getattr(result, "plan", None) is not None:
            execution["native_output_group"] = dict(
                kind=result.plan.kind,
                count=len(results),
                completed_generations=result.completed_generations,
            )
        execution["native_vision_source"].update(output=output, output_count=len(results))
        item.state["_editor_request"] = {"_editor_operation": ticket}
        item.state["_editor_publication"] = dict(
            kind="segment-results", results=results, output=output, execution=execution
        )
        return
    if not result or len(result) != 1:
        raise ValueError("An editor operation must finish with exactly one image artifact.")
    item = data.get("_job") or current_job()
    if item is None:
        raise RuntimeError("Editor publication requires its owned worker job.")
    original = getattr(result[0], "original", result[0])
    frame = describe_frame(original)
    parameters = image_metadata(original).get("parameters", {})
    if isinstance(parameters, str):
        parameters = json.loads(parameters)
    execution = dict(parameters) if isinstance(parameters, dict) else {}
    step = data.get("_image_workflow_step")
    if step is not None:
        from ruinedfooocus.features.image_editing.image_workflows import execution_metadata

        execution = execution_metadata(step, frame.size, actual=execution)
    else:
        processing = data.get("_sampling_captured") is False
        execution["kind"] = "processing" if processing else "generation"
        execution["operation"] = ticket.operation
        execution["geometry"] = dict(
            policy=data.get("image_resize_mode", "preserve"),
            source=list(ticket.source.frame.size),
            result=list(frame.size),
        )
        from ruinedfooocus.features.image_processing.still_image_utilities import ADJUSTMENT_KINDS

        adjustment = ticket.operation in ADJUSTMENT_KINDS
        if adjustment:
            execution["geometry"]["policy"] = "native " + str(
                data.get("transform_operation", ticket.operation)
            )
            if ticket.source.frame.dtype != frame.dtype:
                execution["precision_conversion"] = (
                    f"native adjustment output export: {ticket.source.frame.dtype} to {frame.dtype}"
                )
        if ticket.source.frame.alpha != "none" and frame.alpha == "none":
            if (
                ticket.operation == "image-mask"
                and execution.get("image_utility_source", {}).get("mask_role")
                == "inpaint-selection"
            ):
                execution["alpha_policy"] = "explicit grayscale selection mask extraction"
            elif data.get("comfy_workflow"):
                # A ComfyUI workflow decides its output (a depth map has no alpha).
                execution["alpha_policy"] = "ComfyUI workflow output"
            elif not _source_has_opaque_alpha(ticket.source):
                raise ValueError("This image operation did not preserve its source alpha.")
            else:
                validate_editor_data(data)
                execution["alpha_policy"] = "discard redundant fully opaque source alpha"
    source_conversion = data.get("image_source", {}).get("conversion")
    if source_conversion and source_conversion != "none":
        execution["precision_conversion"] = source_conversion
    item.state["_editor_request"] = {"_editor_operation": ticket}
    if item.state.get("_editor_publication") is not None:
        raise ValueError("Only one editor mutation is allowed per worker job.")
    item.state["_editor_publication"] = (str(original), execution)


def publish_editor_result(item):
    """Called under registry.condition at the existing terminal publication boundary."""
    from ruinedfooocus.features.gallery.editor_session import complete_request, default_store

    pending = item.state.get("_editor_publication")
    original = item.state.get("_editor_original")
    if pending is None and original is None:
        return None
    item.check()
    if isinstance(pending, dict) and pending.get("kind") == "segment-results":
        snapshot = default_store().complete_derived_results(
            item.state["_editor_request"]["_editor_operation"],
            pending["results"],
            output=pending["output"],
            execution=pending["execution"],
            owner=item.owner,
            check_cancelled=item.check,
        )
    elif pending is not None:
        path, execution = pending
        snapshot = complete_request(
            item.state["_editor_request"],
            path,
            execution,
            owner=item.owner,
            check_cancelled=item.check,
        )
    else:
        path, execution = original
        snapshot = default_store().start(path, provenance=execution, owner=item.owner)
    value = dict(status="completed", snapshot=snapshot.to_dict())
    ticket = (item.state.get("_editor_request") or {}).get("_editor_operation")
    if pending is not None and getattr(ticket, "operation_id", None):
        # A guided workflow advances only on the exact operation the worker bound.
        value["operation_id"] = ticket.operation_id
    item.state["editor_result"] = value
    item.state.pop("_editor_publication", None)
    item.state.pop("_editor_original", None)
    if item.external is not None:
        item.external.editor_result = value
    return value


def stage_editor_original(path):
    from ruinedfooocus.features.gallery.editor_session import describe_frame
    from ruinedfooocus.features.gallery.image_metadata import read_metadata
    from ruinedfooocus.features.image_processing.native_image_formats import image_metadata

    item = current_job()
    if item is None:
        raise RuntimeError("A new editor image requires its owned worker job.")
    item.check()
    describe_frame(path)
    if item.state.get("_editor_publication") or item.state.get("_editor_original"):
        raise ValueError("Only one image mutation is allowed per Chat turn.")
    item.state["_editor_original"] = (
        str(path),
        read_metadata(image_metadata(path).get("parameters")) or {},
    )


def discard_editor_result(item, *, status):
    if status == "error":
        status = "failed"
    original = item.state.pop("_editor_original", None)
    request = item.state.get("_editor_request")
    if request is None or item.state.get("editor_result", {}).get("status") == "completed":
        if original is not None:
            item.state["editor_result"] = dict(status=status, snapshot=None)
        return
    from ruinedfooocus.features.gallery.editor_session import cancel_request, fail_request

    function = cancel_request if status in ("cancelled", "stale") else fail_request
    function(request, owner=item.owner)
    item.state.pop("_editor_publication", None)
    item.state["editor_result"] = dict(status=status, snapshot=None)


def publish_image_tool_error(item, continuation, error):
    from ruinedfooocus.features.chat.chat_tools import image_tool_error

    with registry.condition:
        if item.terminal or item.state.get("image_tool_terminal"):
            return
        terminal = image_tool_error(
            continuation.request.call_id,
            continuation.request.name,
            error,
            cancelled=item.cancelled.is_set(),
        )
        add_result(item.task_id, "image_tool_result", terminal)
        item.state["image_tool_terminal"] = True


def editor_result(task_id):
    """Owner-protected bounded status for the existing UI terminal callback."""
    from copy import deepcopy

    item = registry.get(task_id)
    with registry.condition:
        return deepcopy(item.state.get("editor_result"))


def image_stage(function):
    @wraps(function)
    def run(gen_data):
        from ruinedfooocus.features.image_processing.utility_kinds import is_native_utility

        item = gen_data.get("_job") or current_job()
        if item is None:
            raise RuntimeError("Image execution requires an owned worker job")
        request = gen_data
        gen_data = dict(gen_data, _job=item)
        from ruinedfooocus.features.models.effective_image_plan import get_effective_image_plan

        plan = get_effective_image_plan(gen_data)
        if plan is not None:
            plan.verify_request(gen_data)
        if gen_data.get("_editor_operation") is not None:
            validate_editor_data(gen_data, start=True)
        from ruinedfooocus.features.generation.image_preparation import image_control_data
        from ruinedfooocus.features.image_processing.image_composition import handles

        control = control_tools.get_settings(gen_data) or {}
        if not (is_native_utility(control.get("type")) or handles(control.get("type"))):
            control = control_tools.get_settings(image_control_data(gen_data)) or {}
        # Background removal runs on the image device through ComfyUI.
        group = "upscale" if control.get("type") == "upscale" else "image"
        from ruinedfooocus.features.prompting.local_model import prompt_preparation_scope

        with (
            prompt_preparation_scope(item, gen_data),
            service_scope(group, shared.state, item=item),
        ):
            with registry.condition:
                if item.cancelled.is_set():
                    raise model_management.InterruptProcessingException()
                if group != "rembg":
                    model_management.interrupt_current_processing(False)
                item.state["native_active"] = group != "rembg"
            try:
                result = function(gen_data)
                if gen_data.get("_generation_failed"):
                    # The caller's copy ends Generate forever after a failure.
                    request["_generation_failed"] = True
                if gen_data.get("_editor_operation") is not None:
                    if gen_data.get("_generation_failed") and not result:
                        # The failure is already reported; close the request
                        # instead of adding a second, misleading error.
                        discard_editor_result(item, status="failed")
                    else:
                        try:
                            stage_editor_result(gen_data, result)
                        except Exception:
                            # A refused result (alpha lost, wrong size...) must not
                            # stay in Gallery: the pipeline already wrote it.
                            from ruinedfooocus.features.gallery.editor_outputs import (
                                remove_unpublished_outputs,
                            )

                            remove_unpublished_outputs(result)
                            raise
                return result
            finally:
                with registry.condition:
                    item.state.pop("native_active", None)
                    cleanup_interrupt(item)

    return run


@contextmanager
def chat_stage(gen_data=None):
    item = (gen_data or {}).get("_job") or current_job()
    standalone = item is None
    if standalone:
        item = registry.create()
    try:
        with job_scope(item), service_scope("chat", shared.state, item=item):
            yield
    finally:
        if standalone:
            registry.finish(item)


def chat_operation(function):
    @wraps(function)
    def run(*args, **kwargs):
        with chat_stage():
            return function(*args, **kwargs)

    return run


@contextmanager
def image_handoff(gen_data, chat, original_model, original_vision, *, keep_loaded=False):
    """Inline compact handoff; retain conversation/settings, never double-queue.
    With keep_loaded the chat model stays in VRAM beside the image job (it fits)."""
    if keep_loaded:
        # Without keep_loaded the image job's own scope released the chat model.
        from ruinedfooocus.app.resource_lifecycle import keep_loaded as keep_service

        with chat_stage(gen_data), keep_service("chat"):
            yield
        return
    with chat_stage(gen_data):
        item = current_job()
        prepared = gen_data.get("_chat_preparation") or getattr(chat, "_prepared_request", None)
        chat.unload()
        error = None
        try:
            yield
        except BaseException as caught:
            error = caught
            raise
        finally:
            shared.state["pipeline"] = chat
            # After a stop or a runtime failure the chat model stays unloaded; the
            # next chat turn loads it again.
            if not (item.cancelled.is_set() or isinstance(error, RuntimeError)):
                # A Chat review of the image needs the model's projector: load it now
                # instead of twice (without it here, then with it for the review).
                vision = original_vision or bool(gen_data.get("_review_vision"))
                # A prepared request carries its own projector (none for a text-only
                # turn) and wins over vision: use it only when it matches.
                options = (
                    {"prepared": prepared}
                    if prepared is not None and bool(getattr(prepared, "projector", None)) == vision
                    else {}
                )
                chat.load_base_model(original_model, vision=vision, **options)


# PNG is lossless at every level. Level 4 writes a 4096 px result in about half the
# time of Pillow's default 6 for a file 1-3% larger (measured 2026-11-19).
PNG_COMPRESS_LEVEL = 4
# Longest side of an in-progress preview file; the viewer scales it to fit.
STEP_PREVIEW_SIZE = 1024
# Seconds between step preview images (about four a second).
STEP_PREVIEW_INTERVAL = 0.25


def _preview_path(gen_data):
    paths = gen_data.get("_image_capture_paths") or shared.path_manager
    base = Path(paths.model_paths["temp_preview_path"]).resolve()
    outputs = Path(paths.model_paths["temp_outputs_path"]).resolve()
    # Step previews and a batch's preview grid are working files: they live in the
    # cache (served like other cache previews), never among the results in outputs.
    from ruinedfooocus.core.cache_contract import configured_cache_root

    cache = configured_cache_root(paths)
    previews = (cache / "native-image-previews").resolve()
    if previews.is_relative_to(cache):
        base = previews / base.name
    elif not base.is_relative_to(outputs):
        base = outputs / base.name
    item = gen_data.get("_job") or current_job()
    token = item.identity.token if item is not None else str(gen_data.get("task_id", "inline"))
    return str(base.with_name(f"{base.stem}-{token}{base.suffix}"))


def _save_step_preview(frame, gen_data, *, final=False):
    """Write a step preview atomically to a fresh path so readers never see a truncated JPEG."""
    import os

    base = Path(_preview_path(gen_data))
    base.parent.mkdir(parents=True, exist_ok=True)
    seq = int(gen_data.get("_preview_seq", 0)) + 1
    gen_data["_preview_seq"] = seq
    target = base if final else base.with_name(f"{base.stem}-{seq}{base.suffix}")
    tmp = target.with_name(f".{target.stem}.tmp")
    try:
        frame.save(tmp, format="JPEG", optimize=final, quality=70 if final else 35)
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    history = gen_data.setdefault("_preview_history", [])
    history.append(target)
    while len(history) > 2:
        old = history.pop(0)
        if old != target:
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass
    gen_data["_last_preview_path"] = str(target)
    return str(target)


def is_sha256_hash(input_string):
    # Check if the string is exactly 64 characters long
    if len(input_string) != 64:
        return False
    # Check if the string consists only of hexadecimal characters
    return all(c in "0123456789abcdefABCDEF" for c in input_string)


@image_stage
def _process(gen_data):
    # Preparation replaces gen_data with new dicts; the outcome goes to the caller's.
    from ruinedfooocus.features.image_processing.utility_kinds import (
        is_native_utility,
        skips_generation,
    )

    request = gen_data
    listed = getattr(gen_data.get("_api_job"), "listed", False)
    index = gen_data.get("index") or (0, 1)
    if listed:
        gen_data.pop("silent", None)  # A run shown in the Queue says how far it is.
    from ruinedfooocus.features.image_processing import still_image_utilities as depth_utilities

    check_interrupt(gen_data)
    from ruinedfooocus.features.models.effective_image_plan import get_effective_image_plan

    effective_plan = get_effective_image_plan(gen_data)

    def metadata_hashes(category, name):
        models = gen_data.get("_image_capture_models")
        if models is None:
            return (get_checkpoint_hashes if category == "checkpoints" else get_lora_hashes)(name)
        from ruinedfooocus.core.util import _get_model_hashes

        cache = getattr(models, "cache_paths", {}).get(category)
        return (
            _get_model_hashes(Path(cache) / Path(name).name)
            if cache is not None
            else {"SHA256": ""}
        )

    res = []
    from ruinedfooocus.features.generation.request_metadata import (
        metadata_intent,
        restore_utility_metadata,
    )

    from ruinedfooocus.features.image_processing import image_composition

    composition_utility = image_composition.handles(
        control_tools.get_settings(gen_data).get("type")
    )
    native_utility = composition_utility or is_native_utility(
        control_tools.get_settings(gen_data).get("type", "")
    )
    if composition_utility:
        gen_data = image_composition.worker_data(gen_data)
        imported = None
    elif native_utility:
        if depth_utilities.is_utility(control_tools.get_settings(gen_data).get("type")):
            worker_data = depth_utilities.worker_data
        elif control_tools.get_settings(gen_data).get("type", "").lower() == "restore-seedvr2":
            from ruinedfooocus.features.image_processing.native_seedvr2 import worker_data
        else:
            from ruinedfooocus.features.image_processing.native_vision import worker_data

        gen_data = worker_data(gen_data)
        imported = None
    else:
        gen_data, imported = metadata_intent(gen_data)
    sampling = not native_utility and not skips_generation(
        control_tools.get_settings(gen_data).get("type", "")
    )
    if sampling and gen_data.get("_sampling_captured") is False:
        raise ValueError("This utility request needs a new generation submission before sampling.")
    captured_loras = (
        effective_plan.loras_for_prompt(gen_data["prompt"])
        if sampling and effective_plan is not None
        else None
    )
    # Imported model/control intent chooses the defaults; imported sampling wins later.
    initial_family = (
        effective_plan.family
        if sampling and effective_plan is not None
        else shared.models.get_model_base(
            shared.models.get_models_by_path("checkpoints", gen_data.get("base_model_name", ""))
        )
        if sampling
        else None
    )
    if sampling and not gen_data.get("_sampling_captured"):
        gen_data = shared.performance_settings.apply(gen_data, initial_family)
    if (
        not native_utility
        and "_api_job" not in gen_data
        and gen_data.get("task_type") != "tool_call"
    ):
        component_snapshot = gen_data.get("image_component_overrides")
        gen_data = (
            process_metadata(gen_data) if sampling else restore_utility_metadata(gen_data, imported)
        )
        from ruinedfooocus.features.image_editing.reference_adapters import (
            omit_inactive_ui_reference,
        )

        gen_data = omit_inactive_ui_reference(gen_data, control_tools.get_settings(gen_data))
        if component_snapshot is not None:
            gen_data["image_component_overrides"] = component_snapshot

    route_data = (
        dict(gen_data, prompt="") if gen_data.get("_bound_image_tool") is True else gen_data
    )
    if effective_plan is not None and effective_plan.checkpoint_path:
        route_data = dict(route_data, base_model_name=effective_plan.checkpoint_path)
    pipeline = pipelines.update(route_data)
    if "image_engine_route" in route_data:
        gen_data["image_engine_route"] = route_data["image_engine_route"]
    if pipeline is None:
        raise RuntimeError("No generation pipeline was selected.")
    # Only pipelines that need it define parse_gen_data; its own errors must
    # reach the job instead of running with unparsed data.
    parse_gen_data = getattr(pipeline, "parse_gen_data", None)
    if parse_gen_data is not None:
        gen_data = parse_gen_data(gen_data)

    image_number = gen_data["image_number"]

    loras = []

    for lora_data in gen_data["loras"] if sampling and gen_data["loras"] is not None else []:
        if is_sha256_hash(lora_data[0]):
            hash = lora_data[0]
        else:
            hash = None

        weight, name = lora_data[1].split(" - ", 1)
        if name != "None":
            loras.append({"name": name, "weight": float(weight), "hash": hash})

    if sampling:
        # audio.cpp and the mesh tools load no image model: no such message for them.
        if (
            "silent" not in gen_data
            and not gen_data.get("audiocpp_model")
            and not gen_data.get("mesh_tool")
        ):
            _publish_output(
                [
                    gen_data["task_id"],
                    "preview",
                    (-1, f"Loading base model: {gen_data['base_model_name']}", None),
                ]
            )

        if "base_model_hash" not in gen_data:
            gen_data["base_model_hash"] = metadata_hashes(
                "checkpoints",
                effective_plan.checkpoint_path
                if effective_plan is not None
                else gen_data["base_model_name"],
            )["SHA256"]

        pipeline.load_base_model(
            effective_plan.checkpoint_path
            if effective_plan is not None and "sdcpp" not in pipeline.pipeline_type
            else gen_data["base_model_name"],
            hash=gen_data.get("base_model_hash", None),
            **(
                {"component_overrides": gen_data["image_component_overrides"]}
                if "image_component_overrides" in gen_data and "sdxl" in pipeline.pipeline_type
                else {}
            ),
            **(
                {"prepared_data": gen_data}
                if "sdxl" in pipeline.pipeline_type and "sdcpp" not in pipeline.pipeline_type
                else {}
            ),
        )

        if "silent" not in gen_data and loras:
            _publish_output([gen_data["task_id"], "preview", (-1, "Loading LoRA models ...", None)])
    elif not native_utility:
        # Retain the utility's initializer without resolving a diffusion checkpoint.
        controls = control_tools.get_settings(gen_data)
        utility_name = controls.get("upscaler") or gen_data.get("rembg_native_model")
        pipeline.load_base_model(utility_name or controls.get("type"), hash=None)

    steps = gen_data["custom_steps"] if sampling else 1
    gen_data["steps"] = steps

    resolutions = gen_data.get("_image_capture_resolutions") or getattr(
        shared, "resolution_settings", None
    )
    if not sampling:
        source = gen_data.get("input_image")
        width, height = (
            image_composition.captured(gen_data).output_size
            if composition_utility
            else source.size
            if source is not None
            else (1, 1)
        )
        if gen_data.get("controlnet", {}).get("type") == "restore-seedvr2":
            width, height = gen_data["custom_width"], gen_data["custom_height"]
        gen_data["width"], gen_data["height"] = width, height
    elif gen_data["aspect_ratios_selection"] == resolutions.CUSTOM_RESOLUTION:
        width, height = (gen_data["custom_width"], gen_data["custom_height"])
    else:
        width, height = resolutions.aspect_ratios[gen_data["aspect_ratios_selection"]]

    if "width" in gen_data:
        width = gen_data["width"]
    else:
        gen_data["width"] = width
    if "height" in gen_data:
        height = gen_data["height"]
    else:
        gen_data["height"] = height

    from ruinedfooocus.features.generation.size_plan import KEY as SIZE_PLAN_KEY, SizePlan

    size_plan = gen_data.get(SIZE_PLAN_KEY)
    if isinstance(size_plan, SizePlan):
        width, height = size_plan.content
        gen_data["width"], gen_data["height"] = width, height

    try:
        seed = int(gen_data["seed"])
    except (KeyError, TypeError, ValueError, OverflowError):
        seed = -1
    max_seed = 2**32
    if not isinstance(seed, int) or seed == -1:
        seed = random.randint(0, max_seed)

    def output_kind():
        """What this job makes, for the progress text."""
        if gen_data.get("audiocpp_model"):
            from ruinedfooocus.backends.audiocpp import models as audiocpp_models

            task = str(gen_data["audiocpp_model"]).rsplit("@", 1)[-1]
            # Speech recognition, VAD and other analysis tasks return text.
            return (audiocpp_models.TASKS.get(task) or {}).get("output", "audio")
        if gen_data.get("mesh_tool"):
            return "3d"
        return gen_data.get("comfy_media") or "image"

    def making(kind=None):
        from ruinedfooocus.core.translation_manager import localize

        noun = {
            "video": "Generating the video",
            "audio": "Generating the audio",
            "3d": "Generating the 3D model",
        }.get(kind or output_kind(), "Generating the image")
        text = localize(noun, None)
        if image_number > 1:
            text += f" {i + 1}/{image_number}"
        return text

    def stage(words, sampler, samplers):
        """ComfyUI starts a node: say what it does; a sampler starts its share."""
        if "silent" in gen_data:
            return
        check_interrupt(gen_data)
        from ruinedfooocus.core.translation_manager import localize

        gen_data["_node_is_sampler"] = bool(sampler)
        gen_data["_stage_words"] = words
        if sampler:
            gen_data["_sampler_stage"] = (sampler, samplers)
            gen_data.pop("_step_rate", None)  # each sampler's own pace
            return
        prefix = f"{making()} · " if image_number > 1 else ""
        _publish_output(
            [
                gen_data["task_id"],
                "preview",
                (gen_data.get("_last_percent", -1), prefix + localize(words, None), None),
            ]
        )

    def callback(step, x0, x, total_steps, y):
        check_interrupt(gen_data)
        if "silent" in gen_data:
            return
        if gen_data.get("_node_is_sampler") is False:
            # A node other than a sampler counting its own work (depth estimation,
            # mesh building): its count goes in the text; the bar stays where the
            # samplers left it.
            from ruinedfooocus.core.translation_manager import localize

            prefix = f"{making()} · " if image_number > 1 else ""
            words = localize(gen_data.get("_stage_words") or "Working", None)
            _publish_output(
                [
                    gen_data["task_id"],
                    "preview",
                    (
                        gen_data.get("_last_percent", -1),
                        f"{prefix}{words} · {step}/{total_steps or steps}",
                        None,
                    ),
                ]
            )
            return

        # With one image the last step needs no preview: the finished image follows.
        # Its progress is still reported, or the bar would freeze on the step
        # before while the image decodes and saves.
        last_single = (
            (not gen_data["generate_forever"])
            and shared.state["preview_total"] == 1
            and step >= (total_steps or steps)
        )
        if last_single:
            y = None

        from ruinedfooocus.app.progress_rate import Rate, describe
        from ruinedfooocus.core.translation_manager import localize

        speed, left = gen_data.setdefault("_step_rate", Rate()).update(step, total_steps or steps)
        pace = describe(speed, left)

        grid_xsize = math.ceil(math.sqrt(shared.state["preview_total"]))
        grid_ysize = math.ceil(shared.state["preview_total"] / grid_xsize)
        grid_max = max(grid_xsize, grid_ysize)
        pwidth = int(width * grid_xsize / grid_max)
        pheight = int(height * grid_ysize / grid_max)
        if shared.state["preview_grid"] is None:
            shared.state["preview_grid"] = Image.new("RGB", (pwidth, pheight))
        if y is not None:
            if isinstance(y, Image.Image):
                image = y
            elif isinstance(y, str):
                image = Image.open(y)
            else:
                image = Image.fromarray(y)
            grid_xpos = int((shared.state["preview_count"] % grid_xsize) * (pwidth / grid_xsize))
            grid_ypos = int(
                math.floor(shared.state["preview_count"] / grid_xsize) * (pheight / grid_ysize)
            )
            final = step >= total_steps
            # A step preview is a small decoded estimate shown scaled in the viewer.
            # Enlarging it to the full output and optimising the JPEG on every step
            # cost more the larger the output; only the finished grid keeps full size.
            image = image.resize(
                (int(width / grid_max), int(height / grid_max)),
                Image.BICUBIC if final else Image.BILINEAR,
            )
            shared.state["preview_grid"].paste(image, (grid_xpos, grid_ypos))
            frame = shared.state["preview_grid"]
            longest = max(frame.size)
            if not final and longest > STEP_PREVIEW_SIZE:
                scale = STEP_PREVIEW_SIZE / longest
                frame = frame.resize(
                    (max(1, round(frame.width * scale)), max(1, round(frame.height * scale))),
                    Image.BILINEAR,
                )
            # Step previews are written at most a few times a second; the final
            # frame always is. Progress still updates on every step.
            now = time.monotonic()
            if final or now - gen_data.get("_preview_written_at", 0.0) >= STEP_PREVIEW_INTERVAL:
                gen_data["_preview_written_at"] = now
                preview = _save_step_preview(frame, gen_data, final=final)
            else:
                preview = None
        else:
            preview = None

        if gen_data.get("task_type", None) != "tool_call" or listed:
            percent = int(
                100
                * (index[0] + _image_progress(gen_data, i, step, steps, total_steps, image_number))
                / max(index[1], 1)
            )
            # The bar never moves back (a second sampler, a new image's start), and
            # stops short of full while decoding, baking and saving still run: the
            # finished job fills it.
            percent = min(95, max(percent, gen_data.get("_last_percent", 0)))
            gen_data["_last_percent"] = percent
            sampler, samplers = gen_data.get("_sampler_stage") or (0, 0)
            text = making()
            if samplers > 1:
                text += " · " + localize("stage {k}/{n}", None, k=sampler, n=samplers)
            text += " · " + localize(
                "step {step}/{total}", None, step=step, total=total_steps or steps
            )
            if pace:
                text += f" · {pace}"
            _publish_output(
                [
                    gen_data["task_id"],
                    "preview",
                    (
                        percent,
                        (
                            localize(
                                {
                                    "video": "Decoding and saving the video...",
                                    "audio": "Decoding and saving the audio...",
                                    "3d": "Building and saving the 3D model...",
                                    "text": "Saving the result...",
                                    "midi": "Saving the result...",
                                }.get(output_kind(), "Decoding and saving the image..."),
                                None,
                            )
                            if last_single and sampler >= samplers
                            else text
                        ),
                        preview,
                    ),
                ]
            )

    # Requests built without an image source omit these optional fields.
    gen_data.setdefault("input_image", None)
    gen_data.setdefault("main_view", None)

    stop_batch = False
    from ruinedfooocus.features.generation.image_output_batches import (
        PLAN_KEY,
        ImageOutputBatch,
        ImageBatchArtifacts,
    )

    output_plan = gen_data.get(PLAN_KEY)
    completed_groups = 0
    prompt_styles = gen_data["style_selection"] if sampling else []
    if control_tools.get_settings(gen_data).get("preserve_details"):
        prompt_styles = []
    # A pipeline may enlarge the size or drop the plan for one image (latent hires
    # fix does); every image of the batch starts from the requested size again.
    base_size = gen_data["width"], gen_data["height"]
    for i in range(max(image_number, 1)):
        for key in ("_sampler_stage", "_node_is_sampler", "_stage_words"):
            gen_data.pop(key, None)
        gen_data["seed"] = abs(seed)  # Update seed
        gen_data["width"], gen_data["height"] = base_size
        gen_data.pop("_hires_base_size", None)
        gen_data.pop("_progress_hires", None)
        if isinstance(size_plan, SizePlan):
            gen_data[SIZE_PLAN_KEY] = size_plan
        if "_native_tensor_plan" in gen_data:
            gen_data["_native_tensor_generation_index"] = i
        start_step = 0
        denoise = None
        with TimeIt("Pipeline process"):
            try:
                check_interrupt(gen_data)
                p_txt, n_txt = (
                    ("", "")
                    if not sampling
                    else process_prompt(
                        prompt_styles, gen_data["prompt"], gen_data["negative"], gen_data
                    )
                )
                if not sampling:
                    used_loras = []
                else:
                    distance = float(i) / max(image_number - 1.0, 1.0)
                    p_txt = shift_attention(p_txt, distance)
                    n_txt = shift_attention(n_txt, distance)
                    check_interrupt(gen_data)
                    # Load LoRAs
                    parsed_loras, p_txt, n_txt = parse_loras(p_txt, n_txt)
                    used_loras = merge_loras(
                        loras,
                        parsed_loras,
                        (gen_data.get("_image_capture_models") or shared.models).get_names("loras")
                        if parsed_loras
                        else [],
                    )
                    if (
                        effective_plan is not None
                        and "sdxl" in pipeline.pipeline_type
                        and "sdcpp" not in pipeline.pipeline_type
                    ):
                        pipeline.load_loras(used_loras, captured_loras=captured_loras)
                    else:
                        pipeline.load_loras(used_loras)
                from ruinedfooocus.features.generation import transparent_output

                cuts_out = sampling and transparent_output.applies(gen_data)
                gen_data["positive_prompt"] = (
                    transparent_output.model_prompt(p_txt) if cuts_out else p_txt
                )
                gen_data["negative_prompt"] = n_txt

                from ruinedfooocus.app.progress_rate import Rate, describe

                token_rate = Rate()

                def writing(tokens, token_rate=token_rate):
                    from ruinedfooocus.core.translation_manager import localize

                    check_interrupt(gen_data)
                    if "silent" not in gen_data:
                        text = localize("Writing the prompt · {count} tokens", None, count=tokens)
                        speed, _ = token_rate.update(tokens)
                        if speed:
                            text += " · " + describe(speed, None, "tok")
                        add_result(gen_data["task_id"], "preview", (-1, text, None))

                callback.status = writing
                callback.stage = stage
                imgs = pipeline.process(
                    gen_data=gen_data,
                    callback=callback,
                )
                if cuts_out and isinstance(imgs, (list, tuple)):
                    # The model drew a plain backdrop; cut it out for real alpha.
                    imgs = transparent_output.cut_out(
                        pipeline,
                        list(imgs),
                        gen_data,
                        gen_data.get("_image_capture_paths") or shared.path_manager,
                        lambda: check_interrupt(gen_data),
                        lambda text: add_result(gen_data["task_id"], "preview", (-1, text, None)),
                    )
            except model_management.InterruptProcessingException:
                shared.state["interrupted"] = True
                stop_batch = True
                imgs = []
            except Exception as iex:
                stop_batch = True
                imgs = []
                traceback.print_exc()
                print(f"ERROR: {iex}")
                if "_api_job" in gen_data or gen_data.get("_raise_errors"):
                    raise
                # Generate forever must not repeat a request that cannot succeed.
                gen_data["_generation_failed"] = request["_generation_failed"] = True
                add_result(gen_data["task_id"], "error", describe_error(iex))

        if not stop_batch:
            if isinstance(imgs, ImageOutputBatch):
                if imgs.plan != output_plan:
                    raise ValueError(
                        "The native image output group was not captured for this request."
                    )
                completed_groups += 1
            elif output_plan is not None:
                raise ValueError(
                    "The native pipeline did not return its captured image output group."
                )

        for output_index, x in enumerate(imgs):
            if gen_data.get("_image_workflow_step") is not None:
                from ruinedfooocus.features.image_editing.image_workflows import (
                    finish_worker_output,
                )

                x = finish_worker_output(gen_data, x)
            from ruinedfooocus.features.image_processing.native_image_formats import (
                advanced_output,
                format_settings,
                write_image,
            )

            export_settings = format_settings(gen_data)
            paths = gen_data.get("_image_capture_paths") or shared.path_manager
            folder = paths.model_paths["temp_outputs_path"]
            from ruinedfooocus.core.media_files import MediaResult

            media = x if isinstance(x, MediaResult) else None
            local_temp_filename = generate_temp_filename(
                folder=folder,
                extension=media.path.suffix[1:] if media else export_settings["output_format"],
            )
            dir_path = Path(local_temp_filename).parent
            dir_path.mkdir(parents=True, exist_ok=True)
            metadata = None
            prompt = (
                {
                    "Prompt": p_txt,
                    "Negative": n_txt,
                    "raw_prompt": gen_data.get("raw_prompt", gen_data.get("prompt", p_txt)),
                    "raw_negative": gen_data.get("raw_negative", gen_data.get("negative", n_txt)),
                    "style_provenance": gen_data.get("style_provenance", {}),
                    "steps": gen_data.get("steps", steps),
                    "cfg": gen_data["cfg"],
                    # Pipelines update the size when img2img/edits keep the source aspect.
                    "width": gen_data.get("width", width),
                    "height": gen_data.get("height", height),
                    "seed": abs(seed),
                    "sampler_name": gen_data["sampler_name"],
                    "scheduler": gen_data["scheduler"],
                    "base_model_name": gen_data["base_model_name"],
                    "base_model_hash": gen_data["base_model_hash"],
                    "loras": [
                        [
                            f"{metadata_hashes('loras', lora['name'])['SHA256']}",
                            f"{lora['weight']} - {lora['name']}",
                        ]
                        for lora in used_loras
                    ],
                    "start_step": start_step,
                    "denoise": gen_data.get("sampling_denoise", denoise),
                    "clip_skip": gen_data["clip_skip"],
                    "comment": gen_data.get(
                        "_image_capture_settings", settings.default_settings
                    ).get("meta_comment", ""),
                    "software": "RuinedFooocus",
                }
                if sampling
                else dict(
                    software="RuinedFooocus",
                    kind="processing",
                    width=gen_data.get("width", width),
                    height=gen_data.get("height", height),
                    controlnet=dict(control_tools.get_settings(gen_data)),
                )
            )
            if sampling and gen_data.get("lora_places"):
                prompt["lora_places"] = gen_data["lora_places"]
            if "image_component_overrides" in gen_data:
                prompt["image_component_overrides"] = dict(gen_data["image_component_overrides"])
            if gen_data.get("rembg_native_model"):
                prompt["rembg_native_model"] = gen_data["rembg_native_model"]
                if gen_data.get("native_background_source"):
                    prompt["native_background_source"] = dict(gen_data["native_background_source"])
            if gen_data.get("native_vision_source"):
                from ruinedfooocus.features.image_processing.native_vision import FIELDS

                prompt = dict(
                    software="RuinedFooocus",
                    width=width,
                    height=height,
                    controlnet=dict(gen_data["controlnet"]),
                )
                if gen_data["controlnet"].get("type", "").lower() == "depth-map":
                    prompt["controlnet"] = {"type": "depth-map"}
                else:
                    prompt.update((key, gen_data[key]) for key in FIELDS if key in gen_data)
                    if prompt.get("native_vision_model"):
                        prompt["native_vision_model"] = Path(prompt["native_vision_model"]).name
                prompt["native_vision_source"] = dict(gen_data["native_vision_source"])
            if gen_data.get("native_seedvr2_source"):
                from ruinedfooocus.features.image_processing.native_seedvr2 import FIELDS

                prompt = dict(
                    software="RuinedFooocus",
                    width=width,
                    height=height,
                    controlnet={"type": "restore-seedvr2"},
                    seed=gen_data["seed"],
                    native_seedvr2_source=dict(gen_data["native_seedvr2_source"]),
                )
                prompt.update((key, gen_data[key]) for key in FIELDS if key in gen_data)
                for key in ("seedvr2_model", "seedvr2_vae"):
                    prompt[key] = Path(prompt[key]).name
            if gen_data.get("native_tensor_source"):
                prompt["native_tensor_source"] = dict(gen_data["native_tensor_source"])
                for key in ():
                    if key in gen_data:
                        prompt[key] = gen_data[key]
            from copy import deepcopy

            for key in (
                "sampling_defaults_source",
                "model_recipe_path",
                "model_recipe_sha256",
                "model_recipe_overrides",
                "clip_layer_source",
                "bernini_lightx2v",
                "sdxl_refiner_model",
                "sdxl_refiner_switch_step",
                "sdxl_refiner_cfg",
                "sdxl_refiner_clip",
                "sdxl_refiner_source",
                "reference_adapter",
                "reference_adapter_model",
                "reference_adapter_vision",
                "reference_adapter_strength",
                "reference_adapter_info",
                "native_edit_recipe",
                "krea_style_lora",
                "krea_style_strength",
                "native_krea_style",
                "native_reference_conditioning",
                "native_inpaint_conditioning",
                "native_instruct_guidance",
                "native_sampling",
                "qwen_layer_count",
                "native_layered_conditioning",
                "native_minimax_image",
                "native_component_layout",
                "gligen_guidance",
                "hypernetwork_guidance",
                "ideogram_magic_prompt",
                "ideogram_snapback_enabled",
                "ideogram_snapback_threshold",
                "ideogram_snapback_blur",
                "ideogram_snapback_feather",
                "ideogram_snapback_shade_match",
                "ideogram_magic_prompt_caption",
                "ideogram_magic_prompt_caption_seed",
                "ideogram_prompt_weights_removed",
                "ideogram_snapback",
                "native_schedule_alpha",
                "native_schedule_beta",
                "native_schedule_mu",
                "native_schedule_std",
                "native_control_recipe",
            ):
                if key in gen_data:
                    prompt[key] = deepcopy(gen_data[key])
            if gen_data.get("face_detail"):
                prompt["face_detail"] = True
            if gen_data.get("hires_enabled"):
                from ruinedfooocus.features.generation.hires_fix import HIRES_FIELDS

                prompt.update(
                    (key, deepcopy(gen_data[key]))
                    for key in HIRES_FIELDS
                    if gen_data.get(key) is not None
                )
            if gen_data.get("_native_gligen_layout") is not None:
                from ruinedfooocus.features.image_editing.gligen_layout import FIELDS

                prompt.update((key, deepcopy(gen_data[key])) for key in FIELDS if key in gen_data)
            if gen_data.get("_native_hypernetwork") is not None:
                from ruinedfooocus.features.image_editing.native_hypernetwork import FIELDS

                prompt.update((key, deepcopy(gen_data[key])) for key in FIELDS if key in gen_data)
            from ruinedfooocus.features.image_editing import native_control_recipes

            for key in native_control_recipes.FIELDS:
                if key in gen_data:
                    prompt[key] = deepcopy(gen_data[key])
            from ruinedfooocus.features.image_editing import lora_hooks

            for key in (*lora_hooks.FIELDS, "native_lora_hooks"):
                if key in gen_data:
                    prompt[key] = deepcopy(gen_data[key])
            if isinstance(imgs, ImageOutputBatch):
                prompt["native_output_group"] = dict(
                    kind=imgs.plan.kind,
                    index=output_index,
                    count=len(imgs),
                    generation_index=i,
                )
                if imgs.metadata:
                    prompt["native_image_output"] = dict(imgs.metadata[output_index])
            if gen_data.get("image_guidance"):
                # Flat effective fields round-trip through imported image
                # metadata; the grouped form also identifies the applied recipe.
                prompt.update(gen_data["image_guidance"])
                prompt["image_guidance"] = dict(gen_data["image_guidance"])
                prompt["reference_image_count"] = gen_data.get("reference_image_count", 0)
            if gen_data.get("image_geometry"):
                prompt["image_geometry"] = gen_data["image_geometry"]
            if gen_data.get("depth_preprocessing"):
                prompt["depth_preprocessing"] = dict(gen_data["depth_preprocessing"])
            if gen_data.get("comfy_template"):
                prompt["image_engine"] = "comfy-template"
                prompt["comfy_template"] = gen_data["comfy_template"]
                # Saved even when empty: a reuse then knows the run used defaults.
                prompt["comfy_template_options"] = dict(
                    gen_data.get("comfy_template_options") or {}
                )
                if gen_data.get("comfy_workflow"):
                    prompt["comfy_workflow"] = gen_data["comfy_workflow"]
                from ruinedfooocus.features.generation import comfy_templates

                if gen_data.get(comfy_templates.AS_IS_KEY):
                    # A workflow run as shipped uses its own models, not the
                    # selected checkpoint: record the workflow as what made it.
                    prompt[comfy_templates.AS_IS_KEY] = True
                    prompt["base_model_name"] = gen_data["comfy_template"]
                    prompt["base_model_hash"] = ""
            if gen_data.get("mesh_tool"):
                # Which engine ran it (ComfyUI on the GPU, or the CPU fallback).
                prompt["image_engine"] = gen_data.get("mesh_tool_engine") or "mesh tools"
                if gen_data.get("mesh_tool_note"):
                    # The CPU fallback's reason and what it dropped (textures).
                    prompt["mesh_tool_note"] = gen_data["mesh_tool_note"]
                prompt["base_model_name"] = f"mesh:{gen_data['mesh_tool']}"
                prompt["base_model_hash"] = ""
                for key in AUDIOCPP_UNUSED_SETTINGS:
                    prompt.pop(key, None)
                prompt["comfy_template_options"] = dict(
                    gen_data.get("comfy_template_options") or {}
                )
            if gen_data.get("audiocpp_model"):
                prompt["image_engine"] = "audio.cpp"
                prompt["base_model_name"] = f"audiocpp:{gen_data['audiocpp_model']}"
                prompt["base_model_hash"] = ""
                # The image pipeline's settings never reached audio.cpp: saved with
                # the clip they would show in the Library and Reuse as if they had.
                for key in AUDIOCPP_UNUSED_SETTINGS:
                    prompt.pop(key, None)
                # Saved even when empty: a reuse then knows the run used defaults.
                prompt["comfy_template_options"] = dict(
                    gen_data.get("comfy_template_options") or {}
                )
            if "upscale" in pipeline.pipeline_type:
                prompt.update(
                    width=_pixel_size(x)[0],
                    height=_pixel_size(x)[1],
                    upscaler=control_tools.get_settings(gen_data)["upscaler"],
                )
            elif media is None and gen_data.get("automatic_upscale") not in (None, "", "Off"):
                from ruinedfooocus.features.generation.automatic_upscale import model_for

                # The saved size is the upscaled image; replay needs the generated one.
                prompt.update(
                    generation_width=prompt["width"],
                    generation_height=prompt["height"],
                    width=_pixel_size(x)[0],
                    height=_pixel_size(x)[1],
                    automatic_upscale=gen_data["automatic_upscale"],
                    upscaler=model_for(gen_data["automatic_upscale"]),
                )
            if gen_data.get("size_plan"):
                prompt["size_plan"] = dict(gen_data["size_plan"])
                prompt["size_mode"] = "target"
                prompt["generation_width"] = gen_data["size_plan"]["content_width"]
                prompt["generation_height"] = gen_data["size_plan"]["content_height"]
                prompt["width"], prompt["height"] = _pixel_size(x)
                prompt["automatic_upscale"] = gen_data.get("automatic_upscale", "Off")
                if gen_data.get("automatic_upscale_target") == "Input image only":
                    prompt["automatic_upscale_target"] = "Input image only"
                    prompt["upscale_source_size"] = gen_data.get("upscale_source_size")
                    prompt["upscale_source"] = gen_data.get("upscale_source")
            if gen_data.get("_hires_base_size") and "size_plan" not in prompt:
                # The saved size is the enlarged output; replay needs the first pass.
                prompt["generation_width"], prompt["generation_height"] = gen_data[
                    "_hires_base_size"
                ]
                # And the saved size is the file's own, not the first pass.
                prompt["width"], prompt["height"] = _pixel_size(x)
            elif media is None and "size_plan" not in prompt:
                # A template's Hires pass enlarges the file, and some models only draw
                # their own size (MiniMax H3: 4096): keep what was asked for as the
                # generation size (what Reuse asks for) and save the file's own size.
                pixel = _pixel_size(x)
                if all(pixel) and pixel != (prompt.get("width"), prompt.get("height")):
                    prompt["generation_width"] = prompt.get("width")
                    prompt["generation_height"] = prompt.get("height")
                    prompt["width"], prompt["height"] = pixel
            if gen_data.get("image_source"):
                prompt["image_source"] = dict(gen_data["image_source"])
            if gen_data.get("control_guide"):
                prompt["control_guide"] = dict(gen_data["control_guide"])
            if gen_data.get("image_utility_source"):
                prompt = depth_utilities.output_metadata(gen_data)
            if gen_data.get("native_composition_source"):
                prompt = dict(
                    software="RuinedFooocus",
                    width=image_composition.captured(gen_data).output_size[0],
                    height=image_composition.captured(gen_data).output_size[1],
                    controlnet=dict(gen_data["controlnet"]),
                    native_composition_source=gen_data["native_composition_source"],
                    **{key: gen_data[key] for key in image_composition.FIELDS},
                    **export_settings,
                )
            from ruinedfooocus.features.image_editing.edit_prompt import attach_metadata

            prompt = attach_metadata(gen_data, prompt)
            if not sampling:
                from ruinedfooocus.features.generation.request_metadata import (
                    attach_source_generation,
                )

                prompt = attach_source_generation(gen_data, prompt)
            if media is not None:
                from ruinedfooocus.features.generation import comfy_templates

                prompt.update(
                    {
                        comfy_templates.MEDIA_KEY: media.kind,
                        "width": media.info.get("width", prompt.get("width")),
                        "height": media.info.get("height", prompt.get("height")),
                    }
                )
                # Sound has no size.
                for key in ("width", "height"):
                    if prompt.get(key) is None:
                        prompt.pop(key)
                for key, field in (
                    (comfy_templates.LENGTH_KEY, "frames"),
                    (comfy_templates.FRAME_RATE_KEY, "frame_rate"),
                    ("duration", "duration"),
                ):
                    if media.info.get(field) is not None:
                        prompt[key] = media.info[field]
                for key in (
                    "media_image_path",
                    "media_video_path",
                    "media_audio_path",
                    "media_model_path",
                ):
                    if gen_data.get(key):
                        prompt[key.removesuffix("_path")] = gen_data[key]
                for key in (
                    comfy_templates.LENGTH_KEY,
                    comfy_templates.FRAME_RATE_KEY,
                    comfy_templates.AUDIO_DURATION_KEY,
                ):
                    # What the user asked for, so Reuse sets the same controls.
                    if gen_data.get(key) not in (None, ""):
                        prompt[f"requested_{key}"] = gen_data[key]
            metadata = PngInfo()
            metadata.add_text("parameters", json.dumps(prompt))
            reused = False

            if "preview_count" not in shared.state:
                shared.state["preview_count"] = 0
            shared.state["preview_count"] += 1
            if media is not None:
                import shutil

                from ruinedfooocus.core.media_files import write_parameters

                shutil.move(str(media.path), str(local_temp_filename))
                write_parameters(local_temp_filename, prompt)
            elif isinstance(x, (str, pathlib.WindowsPath, pathlib.PosixPath)):
                if advanced_output(export_settings) and Path(x).suffix.lower() in (
                    ".png",
                    ".exr",
                    ".avif",
                    ".jpg",
                    ".jpeg",
                    ".webp",
                ):
                    from ruinedfooocus.features.image_processing.native_image_formats import (
                        convert_color,
                        read_export_source,
                    )

                    source = read_export_source(x)
                    prompt["output_source_dtype"] = str(source.pixels.dtype)
                    pixels = convert_color(
                        source.pixels, source.color_space, export_settings["output_color_space"]
                    )
                    prompt.update(export_settings)
                    write_image(local_temp_filename, pixels, export_settings, prompt)
                else:
                    if advanced_output(export_settings):
                        raise ValueError(
                            "This operation did not return a supported still image for native export."
                        )
                    local_temp_filename = x
            elif advanced_output(export_settings):
                prompt.update(export_settings)
                write_image(local_temp_filename, x, export_settings, prompt)
            else:
                if not isinstance(x, Image.Image):
                    x = Image.fromarray(x)
                # An exact repeat (same model, prompt, seed and settings) comes back
                # from ComfyUI's cache with the same pixels: show the picture already
                # saved instead of writing another copy.
                from ruinedfooocus.features.gallery import reused_pictures

                existing = reused_pictures.same_picture(x, json.dumps(prompt))
                if existing is not None:
                    local_temp_filename, reused = existing, True
                else:
                    # Level 4 (see PNG_COMPRESS_LEVEL): the literal keeps this function
                    # self-contained for callers that run it outside this module.
                    x.save(local_temp_filename, pnginfo=metadata, compress_level=4)
                    reused_pictures.remember(x, json.dumps(prompt), local_temp_filename)

            try:
                if reused:
                    raise _AlreadyInLibrary()
                metadata = {
                    "parameters": json.dumps(prompt),
                    "file_path": str(Path(local_temp_filename).relative_to(folder)),
                }
                if media is not None:
                    # As a Library scan records a video: size, length and kind.
                    metadata.update(media.info, media=media.kind)
                if "browser" in shared.shared_cache:
                    shared.shared_cache["browser"].add_image(
                        local_temp_filename,
                        Path(local_temp_filename).relative_to(folder),
                        metadata,
                        commit=True,
                    )
            except _AlreadyInLibrary:
                pass
            except Exception as error:
                print(f"Could not add {Path(local_temp_filename).name} to the Library: {error}")

            display_filename = local_temp_filename
            if media is None and advanced_output(export_settings):
                from ruinedfooocus.core.cache_contract import configured_cache_root
                from ruinedfooocus.features.image_processing.native_image_formats import (
                    display_image,
                )

                display_filename = str(
                    display_image(local_temp_filename, configured_cache_root(paths))
                )
            if media is None and advanced_output(export_settings) and "_api_job" not in gen_data:
                from ruinedfooocus.features.image_processing.native_image_outputs import (
                    NativeImageOutput,
                )

                res.append(NativeImageOutput(str(local_temp_filename), display_filename))
            else:
                res.append(local_temp_filename)
            shared.state["last_image"] = local_temp_filename

        if seed > -1:
            seed += 1
        if stop_batch:
            break
    if output_plan is not None and not stop_batch and completed_groups == max(image_number, 1):
        return ImageBatchArtifacts(
            res,
            output_plan,
            completed_groups,
            tensor_files=gen_data.get("_native_tensor_exports", ()),
        )
    if not stop_batch and gen_data.get("image_utility_source", {}).get("operation") in (
        "wevisone-detect",
        "wevisone-matte",
    ):
        from ruinedfooocus.features.image_processing.wevisone import WeVisOneArtifacts

        return WeVisOneArtifacts(res, gen_data["image_utility_source"])
    return res


def preload_startup_model():
    if not settings.default_settings.get("preload_image_model", False):
        return
    try:
        from ruinedfooocus.features.models.component_profiles import snapshot_request

        request = snapshot_request(
            {"base_model_name": settings.default_settings.get("base_model")},
            shared.models,
            settings.default_settings,
            shared.path_manager,
        )
        captured_source = any(key in request for key in ("_local_diffusers_bundle",))
        if captured_source:
            from ruinedfooocus.features.generation.image_preparation import capture_image_assets

            request = capture_image_assets(
                request,
                shared.path_manager,
                {},
                offline=True,
                models=shared.models,
                values=settings.default_settings,
            )
        pipeline = pipelines.update(request)
        if pipeline is not None:
            pipeline.load_base_model(
                request["base_model_name"],
                **(
                    {"component_overrides": request["image_component_overrides"]}
                    if "image_component_overrides" in request
                    else {}
                ),
                **(
                    {"prepared_data": request}
                    if captured_source
                    and "sdxl" in pipeline.pipeline_type
                    and "sdcpp" not in pipeline.pipeline_type
                    else {}
                ),
            )
    except Exception as error:
        # A missing/broken startup model must not prevent later requests.
        print(f"Startup model: {describe_error(error)}")
        traceback.print_exc()


def worker():
    global _active_job

    def reset_preview():
        shared.state["preview_grid"] = None
        shared.state["preview_count"] = 0

    def process(gen_data):
        # Check some needed items
        if "image_total" not in gen_data:
            gen_data["image_total"] = 1
        if "generate_forever" not in gen_data:
            gen_data["generate_forever"] = False

        shared.state["preview_total"] = max(gen_data["image_total"], 1)
        # Each job owns this flag. The browser callback's reset can land in the
        # state of the session's previous job, which would leave it unset here.
        shared.state["interrupted"] = False

        results = []

        def run_one(data):
            try:
                return _process(data)
            except model_management.InterruptProcessingException:
                # A Stop between images of a forever run keeps the images already made.
                if not results:
                    raise
                shared.state["interrupted"] = True
                return []

        try:
            while True:
                reset_preview()
                gen_data["index"] = (0, (gen_data["image_total"]))
                if isinstance(gen_data["prompt"], list):
                    tmp_data = gen_data.copy()
                    for prompt in gen_data["prompt"]:
                        tmp_data["prompt"] = prompt
                        if gen_data["generate_forever"]:
                            reset_preview()
                        results.extend(run_one(tmp_data))
                        if tmp_data.pop("_generation_failed", False):
                            gen_data["_generation_failed"] = True
                        if shared.state["interrupted"] or gen_data.get("_generation_failed"):
                            break
                        tmp_data["index"] = (tmp_data["index"][0] + 1, tmp_data["index"][1])
                else:
                    gen_data["index"] = (0, 1)
                    results.extend(run_one(gen_data))

                if gen_data.pop("_generation_failed", False):
                    break
                if not (gen_data["generate_forever"] and not shared.state["interrupted"]):
                    break
                # The next round goes on from the last seed; the same one would repeat
                # its images.
                last = tmp_data if isinstance(gen_data["prompt"], list) else gen_data
                gen_data["seed"] = int(last["seed"]) + 1

            # Prepend preview-grid (maybe)
            if (
                "preview_grid" in shared.state
                and shared.state["preview_grid"] is not None
                and shared.state["preview_total"] > 1
                and ("show_preview" not in gen_data or gen_data["show_preview"])
                and not gen_data["generate_forever"]
            ):
                grid_path = gen_data.get("_last_preview_path") or _preview_path(gen_data)
                if Path(grid_path).is_file():
                    results = [grid_path] + results

            add_result(gen_data["task_id"], "results", results)
        finally:
            from ruinedfooocus.features.gallery.index_store import discard_live_previews

            discard_live_previews(_preview_path(gen_data), keep=results)

    def txt2txt_process(gen_data):

        pipeline = pipelines.update(gen_data)
        if pipeline is None:
            raise RuntimeError("No chat pipeline is available.")

        try:
            parse_gen_data = getattr(pipeline, "parse_gen_data", None)
            if parse_gen_data is not None:
                gen_data = parse_gen_data(gen_data)
            results = pipeline.process(gen_data)
        except Exception as error:
            traceback.print_exc()
            results = {"error": describe_error(error)}

        check_interrupt(gen_data)
        from ruinedfooocus.features.chat.chat_tools import ImageToolContinuation

        if isinstance(results, ImageToolContinuation):
            return results
        add_result(gen_data["task_id"], "results", results)

    def handler(gen_data):
        match gen_data["task_type"]:
            case "external_api":
                group = getattr(gen_data["_api_job"].operation, "resource_group", None) or "utility"
                validate = getattr(gen_data["_api_job"].operation, "validate", None)
                if validate is not None:
                    validate()
                if getattr(gen_data["_api_job"].operation, "compute_required", True):
                    with service_scope(group, shared.state):
                        gen_data["_api_job"].run(gen_data["task_id"])
                else:
                    gen_data["_api_job"].run(gen_data["task_id"])
            case "process":
                process(gen_data)
            case "llama":
                with service_scope("chat", shared.state):
                    return txt2txt_process(gen_data)
            case "chat_image_tool":
                return resume_chat_image_tool(gen_data)
            case _:
                raise ValueError(f"Unknown task type: {gen_data['task_type']}")

    while True:
        selected = registry.take()
        if selected is not None:
            item, task = selected
            _active_job = item
            scope = job_scope(item)
            scope.__enter__()
            deferred = False
            try:
                item.check()
                validate_editor_data(task)
                continuation = handler(task)
                if continuation is not None:
                    defer_chat_image_tool(item, task, continuation)
                    deferred = True
            except (model_management.InterruptProcessingException, CancelledError) as error:
                shared.state["interrupted"] = True
                discard_editor_result(
                    item,
                    status="stale"
                    if isinstance(error, CancelledError) and not item.cancelled.is_set()
                    else "cancelled",
                )
                if task.get("_image_tool_continuation") is not None:
                    publish_image_tool_error(item, task["_image_tool_continuation"], error)
                if "_api_job" in task:
                    task["_api_job"].fail("Generation stopped.")
                elif task.get("task_type") in ("llama", "chat_image_tool"):
                    add_result(
                        task["task_id"],
                        "results",
                        {"error": "The operation was stopped. You can retry."},
                    )
                else:
                    add_result(task["task_id"], "results", [])
            except Exception as error:
                # Loading, metadata and prompt preparation can fail before the
                # sampling try/except. Always finish the request and keep serving.
                traceback.print_exc()
                discard_editor_result(item, status="failed")
                if task.get("_image_tool_continuation") is not None:
                    publish_image_tool_error(item, task["_image_tool_continuation"], error)
                if "_api_job" in task:
                    task["_api_job"].reject(error)
                elif task.get("task_type") in ("llama", "chat_image_tool"):
                    add_result(task["task_id"], "results", {"error": describe_error(error)})
                else:
                    add_result(task["task_id"], "error", describe_error(error))
                    add_result(task["task_id"], "results", [])
            finally:
                try:
                    cleanup_interrupt(item)
                    # Upstream ComfyUI's per-node cleanup; without it the previous
                    # model's Dynamic VRAM pool stays on the GPU (native_step.py).
                    from ruinedfooocus.backends.comfy.native_step import end_native_step

                    end_native_step()
                except Exception as error:
                    # After a driver failure every call to the card fails. The worker must
                    # outlive it: without one RF stayed busy and took no job until a restart.
                    print(f"ERROR: Could not clean up after the job: {describe_error(error)}")
                finally:
                    if deferred:
                        pass
                    elif item.external is not None and not item.external.finished:
                        item.external.fail(
                            "The worker ended before returning a result; retry the request"
                        )
                    elif item.external is None and not item.terminal:
                        # add_result also tells the listeners (job records, UI).
                        add_result(
                            item.task_id,
                            "results",
                            {
                                "error": "The worker ended before returning a result; retry the request"
                            },
                        )
                    if not deferred:
                        if item.state.get("_editor_request"):
                            discard_editor_result(
                                item,
                                status="cancelled" if item.cancelled.is_set() else "failed",
                            )
                        registry.finish(item)
                        api_jobs.pop(item.task_id, None)
                    _active_job = None
                    scope.__exit__(None, None, None)
                    task = None


# The most extra image runs one Chat turn may make: up to 4 requested images, each
# with up to 3 Review rounds (Settings allow 0-3). This is the hard stop.
MAX_REVIEW_ROUNDS = 3
MAX_TOOL_ROUNDS = 4 * (1 + MAX_REVIEW_ROUNDS) - 1


def defer_chat_image_tool(item, data, continuation):
    """Prepare a validated Chat action after its outer compute scope has exited."""
    from ruinedfooocus.app.api_runtime import prepare_chat_image_tool
    from ruinedfooocus.app.preparation_admission import preparation_admission
    from ruinedfooocus.features.chat.chat_tools import ImageToolContinuation

    if not isinstance(continuation, ImageToolContinuation):
        raise TypeError("The Chat worker returned an invalid continuation")
    if item.state.get("image_tool_dispatched"):
        raise ValueError("Only one image tool action is allowed per Chat turn")
    if continuation.request.owner != item.owner:
        raise PermissionError("The image tool belongs to a different session")
    item.check()
    item.state["image_tool_dispatched"] = True

    def prepare():
        item.check()
        result = prepare_chat_image_tool(
            continuation.request,
            gen_data=data,
            pipeline=continuation.pipeline,
            check_cancelled=item.check,
        )
        item.check()
        return result

    def ready(prepared):
        resumed = dict(
            data,
            task_type="chat_image_tool",
            _image_tool_continuation=continuation,
            _prepared_image_tool=prepared,
        )
        if registry.enqueue(item, resumed):
            start_worker()

    def failed(error):
        discard_editor_result(
            item,
            status="cancelled"
            if item.cancelled.is_set()
            else "stale"
            if isinstance(error, CancelledError)
            else "failed",
        )
        publish_image_tool_error(item, continuation, error)
        add_result(item.task_id, "results", {"error": describe_error(error)})
        registry.finish(item)

    item.preparation = preparation_admission.submit(
        prepare, ready, failed, cancelled=item.cancelled
    )


def resume_chat_image_tool(data):
    """Resume the same owned job; a nested image action never creates another job."""
    from ruinedfooocus.app.api_runtime import execute_chat_image_tool
    from ruinedfooocus.features.chat.chat_tools import dispatch_image_tool, public_image_tool_result

    continuation = data["_image_tool_continuation"]
    check_interrupt(data)
    result = dispatch_image_tool(
        continuation.request,
        lambda request: execute_chat_image_tool(
            request,
            gen_data=data,
            pipeline=continuation.pipeline,
            prepared=data["_prepared_image_tool"],
            check_cancelled=lambda: check_interrupt(data),
        ),
        check_cancelled=lambda: check_interrupt(data),
    )
    check_interrupt(data)
    response = continuation.resume(result)
    check_interrupt(data)
    public = public_image_tool_result(result)
    item = data.get("_job") or current_job()
    from ruinedfooocus.features.chat.chat_tools import ImageToolContinuation

    again = isinstance(response, ImageToolContinuation)
    with registry.condition:
        item.check()
        if result["status"] in ("error", "cancelled"):
            discard_editor_result(item, status=result["status"])
        editor = publish_editor_result(item)
        if editor is not None:
            public["editor"] = editor["snapshot"]
        add_result(data["task_id"], "image_tool_result", public)
        if again:
            # Review found a mismatch and Review rounds allow another try: the same
            # job runs the improved prompt (bounded by the rounds, counted here).
            rounds = item.state.get("image_tool_rounds", 0) + 1
            if rounds > MAX_TOOL_ROUNDS:
                raise RuntimeError("Too many review rounds for one Chat turn")
            item.state["image_tool_rounds"] = rounds
            item.state["image_tool_dispatched"] = False
            return response
        item.state["image_tool_terminal"] = True
        add_result(data["task_id"], "results", response)


def capture_image_data(data):
    """Freeze an effective sampling recipe before any queue/preparation wait."""
    from ruinedfooocus.features.image_processing.utility_kinds import (
        is_native_utility,
        skips_generation,
    )

    from ruinedfooocus.features.image_processing.image_composition import handles
    from ruinedfooocus.features.image_processing.native_image_formats import format_settings
    from ruinedfooocus.features.generation.image_preparation import (
        capture_image_assets,
        capture_pending_image_selection,
        pending_image_selection,
    )
    from ruinedfooocus.features.models.effective_image_plan import (
        capture_effective_image_plan,
        get_effective_image_plan,
    )
    from copy import copy, deepcopy

    data = dict(data)
    if data.get("mesh_tool"):
        # A mesh tool (features/generation/mesh_tools_pipeline) uses no image model:
        # there is no recipe to freeze and no model file to prepare or download.
        return data
    prompt = data.get("prompt")
    if (
        isinstance(prompt, list)
        and len(prompt) > 1
        and "_api_job" not in data
        and data.get("task_type") != "tool_call"
    ):
        from ruinedfooocus.features.gallery.image_metadata import read_metadata

        if any(read_metadata(value) is not None for value in prompt):
            raise ValueError("Apply saved image settings before starting a prompt batch.")
    if data.get("editor_context") is not None and data.get("_editor_operation") is None:
        from ruinedfooocus.app.api_runtime import bind_editor_source

        data = bind_editor_source(data, data["editor_context"])
    if data.get("_editor_operation") is not None:
        validate_editor_data(data)
    from ruinedfooocus.features.generation.request_metadata import capture_source_generation

    data = capture_source_generation(data)
    controls = control_tools.get_settings(data)
    previous_plan = get_effective_image_plan(data)
    if previous_plan is not None:
        previous_plan.verify_request(data, controls)
    if handles(controls.get("type")):
        result = capture_image_assets(
            dict(data, **format_settings(data)),
            shared.path_manager,
            controls,
            offline=getattr(shared.models, "offline", False),
        )
        result = capture_effective_image_plan(
            dict(result, _sampling_captured=False),
            shared.models,
            {},
            shared.path_manager,
            controls=controls,
        )
        if result.get("_image_workflow_step") is not None:
            from ruinedfooocus.features.image_editing.image_workflows import bind_effective_plan

            result = bind_effective_plan(result, result.get("_effective_image_plan"))
        elif result.get("_editor_operation") is not None:
            from ruinedfooocus.features.gallery.editor_session import bind_effective_plan

            result = bind_effective_plan(result)
        elif result.get("editor_context") is not None:
            from ruinedfooocus.features.gallery.editor_session import capture_request

            result = capture_request(result, result["editor_context"], controls["type"])
        return result
    values = deepcopy(data.get("_image_capture_settings", settings.default_settings))
    performance = data.get("_image_capture_performance")
    if performance is None:
        performance = copy(getattr(shared, "performance_settings", None))
        for key in ("performance_options", "legacy_options"):
            if hasattr(performance, key):
                setattr(performance, key, deepcopy(getattr(performance, key)))
    resolutions = data.get("_image_capture_resolutions")
    if resolutions is None:
        resolutions = copy(getattr(shared, "resolution_settings", None))
        if hasattr(resolutions, "aspect_ratios"):
            resolutions.aspect_ratios = deepcopy(resolutions.aspect_ratios)
    paths = data.get("_image_capture_paths")
    if paths is None:
        paths = copy(shared.path_manager)
        for key in ("paths", "model_paths", "DOWNLOADABLE_FILES"):
            if hasattr(paths, key):
                setattr(paths, key, deepcopy(getattr(paths, key)))
    models = data.get("_image_capture_models")
    if models is None:
        models = copy(shared.models)
        for key in ("model_dirs", "cache_paths", "names", "model_hash"):
            if hasattr(models, key):
                setattr(models, key, deepcopy(getattr(models, key)))
    data.update(
        _image_capture_settings=values,
        _image_capture_performance=performance,
        _image_capture_resolutions=resolutions,
        _image_capture_paths=paths,
        _image_capture_models=models,
    )
    if not is_native_utility(control_tools.get_settings(data).get("type", "")):
        from ruinedfooocus.features.generation.request_metadata import metadata_intent

        data, _ = metadata_intent(data)
    pending = capture_pending_image_selection(
        data, paths, offline=getattr(models, "offline", False)
    )
    if pending is not None:
        from ruinedfooocus.app.api_runtime import _preflight_pending_worker_image
        from ruinedfooocus.features.generation.request_metadata import capture_sampling_replay

        pending = capture_sampling_replay(pending, models)
        return _preflight_pending_worker_image(
            pending, pending_image_selection(pending), resolutions
        )

    def capture_plan(result, *, family=None, bind=True):
        result = capture_effective_image_plan(
            result,
            models,
            values,
            paths,
            family=family,
            controls=control_tools.get_settings(result),
            performance=performance,
            resolutions=resolutions,
        )
        if not bind:
            return result
        if result.get("_image_workflow_step") is not None:
            from ruinedfooocus.features.image_editing.image_workflows import bind_effective_plan

            result = bind_effective_plan(result, result.get("_effective_image_plan"))
        elif result.get("_editor_operation") is not None:
            from ruinedfooocus.features.gallery.editor_session import bind_effective_plan

            result = bind_effective_plan(result)
        elif result.get("editor_context") is not None and result.get("_editor_operation") is None:
            from ruinedfooocus.features.gallery.editor_session import capture_request

            controls = control_tools.get_settings(result)
            operation = (
                "inpaint" if result.get("inpaint_toggle") else controls.get("type") or "generate"
            )
            result = capture_request(result, result["editor_context"], operation)
        return result

    controls = control_tools.get_settings(data)
    from ruinedfooocus.features.models.component_profiles import snapshot_request
    from ruinedfooocus.features.prompting.local_model import capture_prompt_preparation

    result = {key: value if key.startswith("_") else deepcopy(value) for key, value in data.items()}
    result.update(format_settings(result))
    controls = control_tools.get_settings(result)
    from ruinedfooocus.features.generation.size_plan import capture_size_plan

    sampling = not skips_generation(controls.get("type", ""))
    family = None
    if sampling and result.get("base_model_name"):
        family = models.get_model_base(
            models.get_models_by_path("checkpoints", result["base_model_name"], fetch=False)
        )
    from ruinedfooocus.features.image_editing import guide_handoffs

    if result.get(guide_handoffs.HANDOFF_KEY) is not None or guide_handoffs.KEY in result:
        from ruinedfooocus.features.gallery.editor_session import default_store
        from ruinedfooocus.app.resource_lifecycle import current_owner

        result = guide_handoffs.capture_request(
            result, store=default_store(), owner=current_owner(), manager=paths, family=family
        )
        controls = control_tools.get_settings(result)
    if sampling:
        if result.get("base_model_name") and not result.get("_sampling_captured"):
            result = performance.apply(result, family)
            result["_sampling_captured"] = True
        from ruinedfooocus.features.generation.request_metadata import capture_sampling_replay

        result = capture_sampling_replay(result, models)
        controls = control_tools.get_settings(result)
    from ruinedfooocus.features.image_editing.native_control_recipes import capture_source_size

    result = capture_source_size(result, controls)
    result = capture_size_plan(result, resolutions, family=family, controls=controls)
    from ruinedfooocus.features.image_editing.reference_adapters import omit_inactive_ui_reference

    result = omit_inactive_ui_reference(result, controls)
    if not sampling:
        # False records an intentional utility capture; absence is a legacy caller.
        # A later sampling operation must recapture its recipe before enqueue.
        result["_sampling_captured"] = False
        result.pop("image_component_overrides", None)
        result.pop("_local_diffusers_bundle", None)
        from ruinedfooocus.features.generation.image_preparation import omit_generation_conditioning

        result = omit_generation_conditioning(result)
    else:
        result = snapshot_request(result, models, values, paths)
    if sampling:
        result = capture_prompt_preparation(result, values, paths)
        result = capture_plan(result, family=family, bind=False)
    else:
        result.pop("_prompt_preparation", None)
    result = capture_image_assets(
        result,
        paths,
        controls,
        offline=getattr(models, "offline", False),
        models=models,
        values=values,
    )
    # Native operation owners may normalize their own controls during capture.
    # The draft freezes component roles; only this final plan crosses preparation.
    result = dict(result)
    result.pop("_effective_image_plan", None)
    return capture_plan(result, family=family if sampling else None)


def prepare_image_data(data, *, check_cancelled, progress=None):
    from ruinedfooocus.features.generation.image_preparation import (
        pending_image_selection,
        prepare_image_assets,
        prepare_pending_image_selection,
    )

    check_cancelled()
    from ruinedfooocus.features.image_editing import guide_handoffs

    if guide_handoffs.KEY in data:
        from ruinedfooocus.features.gallery.editor_session import default_store
        from ruinedfooocus.features.models.effective_image_plan import get_effective_image_plan
        from ruinedfooocus.app.resource_lifecycle import current_owner

        plan = get_effective_image_plan(data)
        guide_handoffs.validate_request(
            data,
            store=default_store(),
            owner=current_owner(),
            manager=data["_image_capture_paths"],
            family=plan.family,
        )
    if data.get("_editor_operation") is not None:
        validate_editor_data(data)
    if pending_image_selection(data) is not None:
        data = prepare_pending_image_selection(
            data, check_cancelled=check_cancelled, progress=progress
        )
        check_cancelled()
        data = capture_image_data(data)
        if data.get("_editor_operation") is not None:
            validate_editor_data(data)
    data = prepare_image_assets(data, check_cancelled=check_cancelled, progress=progress)
    from ruinedfooocus.features.generation import comfy_templates

    data = comfy_templates.download_missing(
        data, check_cancelled=check_cancelled, progress=progress
    )
    if data.get("_image_workflow_step") is not None:
        from ruinedfooocus.features.image_editing.image_workflows import bind_effective_plan

        data = bind_effective_plan(data, data.get("_effective_image_plan"))
    elif data.get("_editor_operation") is not None:
        from ruinedfooocus.features.gallery.editor_session import bind_effective_plan

        data = bind_effective_plan(data)
    if data.get("_editor_operation") is not None:
        validate_editor_data(data)
    return data


def add_task(gen_data):
    gen_data = dict(gen_data)
    if gen_data.get("task_type") == "process":
        gen_data = capture_image_data(gen_data)
    if gen_data.get("task_type") == "llama" and not gen_data.get("unload"):
        if "image_tool_intent" not in gen_data and gen_data.get("force_image") is True:
            gen_data["image_tool_intent"] = "run"
        from ruinedfooocus.features.chat.model_preparation import capture_chat_request
        from ruinedfooocus.features.chat.llama_models import local_models

        gen_data = capture_chat_request(
            gen_data,
            settings.default_settings,
            shared.path_manager,
            local_models(),
        )
        permissions = gen_data.get("_chat_tool_permissions")
        if permissions is not None:
            permissions.check()
            allow_image = permissions.enable_image_generation
            gen_data["enable_image_generation"] = allow_image
            gen_data["rewrite_image_prompt"] = permissions.rewrite_image_prompt
            gen_data["update_create_prompt"] = permissions.update_create_prompt
        else:
            allow_image = gen_data.get(
                "enable_image_generation", gen_data.get("image_tool_intent") in ("preview", "run")
            )
            gen_data["enable_image_generation"] = allow_image
        if gen_data.get("load_only") or gen_data.get("_chat_attachments") or not allow_image:
            gen_data.pop("image_settings", None)
        elif gen_data.get("image_settings"):
            from copy import deepcopy
            from ruinedfooocus.app.api_runtime import _image_runtime_snapshot

            # A text turn must not validate, acquire or initialize optional image assets.
            gen_data["image_settings"] = deepcopy(gen_data["image_settings"])
            gen_data["_image_capture_runtime"] = _image_runtime_snapshot(shared)
    api_job = gen_data.get("_api_job")
    item = registry.create(
        owner=api_job.owner if api_job is not None else None,
        cancelled=api_job.cancelled if api_job is not None else None,
    )
    item.external = api_job
    editor_request = (
        gen_data if api_job is None else getattr(api_job.operation, "editor_request", {})
    )
    if editor_request.get("_editor_operation") is not None:
        item.state["_editor_request"] = {"_editor_operation": editor_request["_editor_operation"]}
    task_id = item.task_id
    gen_data["task_id"], gen_data["_job"] = task_id, item
    attachments = gen_data.get("_chat_attachments")
    if attachments is not None:
        try:
            attachments.check(item.owner, item.cancelled)
        except Exception:
            registry.finish(item)
            raise
    if api_job is not None:
        api_jobs[task_id] = api_job
        api_job.task_id = task_id
        item.on_finish = lambda: api_jobs.pop(task_id, None)

    def ready(prepared):
        if registry.enqueue(item, prepared.copy()):
            start_worker()

    def failed(error):
        discard_editor_result(item, status="cancelled" if item.cancelled.is_set() else "failed")
        if api_job is not None:
            api_job.reject(error)
            api_jobs.pop(task_id, None)
        else:
            add_result(task_id, "results", {"error": describe_error(error)})
        registry.finish(item)

    def download_amount(received, total, speed=None):
        """'1.20 GiB of 3.90 GiB · 24.5 MiB/s' for a download's progress line."""
        from ruinedfooocus.features.models.checkpoint_tools import format_size

        text = (
            f"{format_size(received)} of {format_size(total)}" if total else format_size(received)
        )
        if speed:
            text += f" · {format_size(speed)}/s"
        return text

    def image_progress(received, total, speed, name=None):
        what = f"Downloading {name}" if name else "Downloading the model's files"
        add_result(
            task_id,
            "preview",
            (
                100 * received / total if total else -1,
                f"{what}: {download_amount(received, total, speed)}",
                None,
            ),
        )

    from ruinedfooocus.features.generation import audiocpp_pipeline

    def report_audio_download(package, status):
        filename = status.get("file") or package
        total, received = status.get("size"), status.get("bytes") or 0
        text = f"Preparing audio.cpp file: {filename}"
        if total:
            text += f" ({download_amount(received, total)})"
        add_result(task_id, "preview", (100 * received / total if total else -1, text, None))

    def prepare_owned():
        item.check()
        validate_editor_data(gen_data)
        from ruinedfooocus.features.prompting.local_model import prepare_prompt_data

        if gen_data.get(audiocpp_pipeline.MODEL_KEY):
            from ruinedfooocus.server.routes.models import managed_job_download

            with managed_job_download("Audio model dependencies", item.cancelled) as track:

                def report(package, status):
                    report_audio_download(package, status)
                    track(status)

                audiocpp_pipeline.prepare_packages(
                    gen_data,
                    offline=shared.models.offline,
                    check_cancelled=item.check,
                    cancelled=item.cancelled.is_set,
                    report=report,
                )
            return prepare_prompt_data(gen_data, cancelled=item.cancelled)
        if gen_data.get("task_type") == "llama" and not gen_data.get("unload"):
            from ruinedfooocus.features.chat.model_preparation import prepare_chat_request
            from ruinedfooocus.server.routes.models import managed_job_download

            with managed_job_download(
                "Chat model dependencies", item.cancelled, byte_progress=True
            ) as track:

                def report_chat_download(received, total, speed):
                    add_result(task_id, "download", (received, total, speed))
                    track({"done": received, "total": total, "speed": speed})

                prepare_chat_request(gen_data, report_chat_download, cancelled=item.cancelled)
        elif api_job is not None and hasattr(api_job.operation, "prepare"):
            api_job.operation.prepare(api_job)
        elif gen_data.get("task_type") == "process":
            from ruinedfooocus.server.routes.models import managed_job_download

            prepare_prompt_data(gen_data, cancelled=item.cancelled)
            with managed_job_download(
                "Workflow dependencies", item.cancelled, byte_progress=True
            ) as track:

                def report_image_download(received, total, speed):
                    image_progress(
                        received, total, speed, report_image_download.current_file["name"]
                    )
                    track(
                        {
                            "done": received,
                            "total": total,
                            "speed": speed,
                            "name": report_image_download.current_file["name"],
                        }
                    )

                # Per job: two preparation workers each name their own file.
                report_image_download.current_file = {"name": None}

                return prepare_image_data(
                    gen_data,
                    check_cancelled=item.check,
                    progress=report_image_download,
                )
        item.check()
        return gen_data

    def prepare():
        with job_scope(item):
            return prepare_owned()

    from ruinedfooocus.features.chat.model_preparation import chat_artifacts
    from ruinedfooocus.features.prompting.local_model import needs_prompt_preparation
    from ruinedfooocus.features.generation.image_preparation import needs_image_preparation
    from ruinedfooocus.features.generation.comfy_templates import (
        missing_downloads as needs_template_files,
    )

    try:
        needs_io = (
            (
                gen_data.get("task_type") == "llama"
                and not gen_data.get("unload")
                and (
                    any(not artifact.destination.is_file() for artifact in chat_artifacts(gen_data))
                    or gen_data.get("load_only")
                    or gen_data.get("_rag_preparation") is not None
                )
            )
            or audiocpp_pipeline.missing_packages(gen_data)
            or needs_prompt_preparation(gen_data)
            or needs_image_preparation(gen_data)
            or (gen_data.get("task_type") == "process" and needs_template_files(gen_data))
            or (api_job is not None and hasattr(api_job.operation, "prepare"))
        )
    except BaseException:
        # These checks read model folders. A failure here (for example an
        # unreachable drive) must not keep the job registered and its slot taken.
        registry.finish(item)
        raise
    if needs_io:
        from ruinedfooocus.app.preparation_admission import preparation_admission

        try:
            item.preparation = preparation_admission.submit(prepare, ready, failed)
        except Exception as error:
            failed(error)
    else:
        ready(gen_data)
    return task_id


_event_listeners_lock = threading.Lock()
_event_listeners = []


def register_event_listener(listener):
    with _event_listeners_lock:
        if listener not in _event_listeners:
            _event_listeners.append(listener)


def _notify_listeners(task_id, flag, product, owner=None):
    with _event_listeners_lock:
        listeners = list(_event_listeners)
    for listener in listeners:
        try:
            listener(task_id, flag, product, owner)
        except Exception:
            pass


# Pipelines use this to add results
def add_result(task_id, flag, product):
    if task_id is None:
        return
    job = api_jobs.get(task_id)
    if job is not None:
        # An API client waits for the result only; a run listed in the Queue shows how far
        # it is.
        if flag == "preview" and getattr(job, "listed", False):
            _notify_listeners(task_id, flag, product, job.owner)
        return
    owner = None
    with registry.condition:
        item = registry.get(task_id, trusted=True)
        if item.terminal:
            return
        owner = item.owner
        if flag == "results" and (
            item.state.get("_editor_publication") or item.state.get("_editor_original")
        ):
            publish_editor_result(item)
        registry.publish(task_id, flag, product)
    _notify_listeners(task_id, flag, product, owner)


worker_thread = None
# Jobs the registry ends itself (cancelled before they ran, stranded by a dying
# worker) reach the same listeners as the worker's own results.
registry.announce = _notify_listeners


def start_worker():
    """Start the serial worker, or restart it after an unexpected exit."""
    global worker_thread
    with task_lock:
        if worker_thread is None or not worker_thread.is_alive():
            worker_thread = threading.Thread(target=_worker_entry, daemon=True)
            worker_thread.start()


def _worker_entry():
    global _startup_preloaded, worker_thread
    try:
        if not _startup_preloaded and settings.default_settings.get("preload_image_model", False):
            from ruinedfooocus.app.resource_lifecycle import JobIdentity, WorkItem

            _startup_preloaded = True
            startup = WorkItem(
                JobIdentity(0, "startup-preload", ("internal", "startup")), threading.Event()
            )
            with job_scope(startup), service_scope("image", shared.state, item=startup):
                preload_startup_model()
        worker()
    except BaseException:
        item = _active_job
        if item is not None:
            job = api_jobs.pop(item.task_id, None)
            if job is not None:
                job.fail("The worker stopped unexpectedly; retry the request")
            else:
                try:
                    add_result(
                        item.task_id,
                        "results",
                        {"error": "The worker stopped unexpectedly; retry the request"},
                    )
                except Exception:  # Failing the job must not hide the worker's error.
                    pass
            registry.finish(item)
        raise
    finally:
        # This thread is still alive while it fails its queue. Let a request that
        # arrives from now on start a new worker instead of waiting for this one.
        with task_lock:
            if worker_thread is threading.current_thread():
                worker_thread = None
        registry.fail_ready("The worker stopped unexpectedly; retry the request")


class _AlreadyInLibrary(Exception):
    """The result reuses a saved picture the Library already lists."""
