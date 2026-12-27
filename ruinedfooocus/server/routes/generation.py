"""Image generation, model configuration, sampling table, and job lifecycle routes."""

import json
from pathlib import Path
import threading
from contextlib import contextmanager
import time

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from ruinedfooocus.server.auth import current_request_owner, require_auth, require_owner_mode
from ruinedfooocus.server.schemas import (
    GenerationDefaultsUpdate,
    GenerationJobRequest,
    ModelOverrideRequest,
    ReplayRequest,
    SavedSizeRequest,
)
from ruinedfooocus.server.ws import ws_manager

router = APIRouter(prefix="/api/v1/generation", tags=["generation"])

_JOBS_LOCK = threading.RLock()
# A job record in one of these states never changes again.
_FINAL = frozenset({"completed", "failed", "cancelled"})
# Events of a job whose record does not exist yet (add_task failed it on the
# submitting thread); the submit route replays them once the record exists.
_EARLY: dict[int, list] = {}
_ON_EVENT = None
_JOBS: dict[int, dict] = {}
_LISTENER_INSTALLED = False


def _ensure_ws_listener():
    global _LISTENER_INSTALLED
    if _LISTENER_INSTALLED:
        return
    from ruinedfooocus.app import async_worker as worker
    from ruinedfooocus.core.media_files import kind as media_kind
    from ruinedfooocus.integrations.media_paths import media_file_url

    def on_worker_event(task_id, flag, product, owner):
        with _JOBS_LOCK:
            job_rec = _JOBS.get(task_id)
            if job_rec is None and flag in ("error", "results", "cancelled"):
                _EARLY.setdefault(task_id, []).append((flag, product, owner))
                while len(_EARLY) > 64:
                    _EARLY.pop(next(iter(_EARLY)))
                return
        if flag == "cancelled":
            # Ended by the queue before it ran (Stop, sign-out): marked once, and
            # announced unless the cancel route already did.
            if job_rec is not None and job_rec.get("status") not in _FINAL:
                job_rec["status"] = "cancelled"
                job_rec["finished_at"] = time.time()
                ws_manager.broadcast_sync("job.cancelled", {"job_id": task_id}, owner=owner)
            return
        if (
            flag in ("error", "results")
            and job_rec is not None
            and job_rec.get("status") == "cancelled"
            and (
                not product
                or flag == "error"
                or (isinstance(product, dict) and product.get("error"))
            )
        ):
            # A cancelled job ends with the engine's interruption error (ComfyUI's
            # execution_interrupted) or an empty result: it stays cancelled, with no
            # job.failed after job.cancelled. A batch cancelled after some results
            # still shows those.
            return
        if flag == "error":
            # An image job reports its failure here, then sends empty results.
            if job_rec is not None:
                job_rec["error"] = str(product)
            return
        if flag == "results" and not product and job_rec is not None and job_rec.get("error"):
            product = {"error": job_rec["error"]}
        if flag == "preview":
            percent, status_text, preview_file = product
            progress_val = max(0.0, min(1.0, float(percent) / 100.0)) if percent >= 0 else None
            preview_url = None
            if preview_file:
                try:
                    preview_path = Path(preview_file)
                    if preview_path.is_file():
                        base_preview = media_file_url(preview_path)
                        sep = "&" if "?" in base_preview else "?"
                        preview_url = f"{base_preview}{sep}v={int(time.time() * 1000)}"
                except Exception:
                    preview_url = None
            if job_rec is not None and job_rec.get("status") in _FINAL:
                return  # A late progress event never revives a cancelled job.
            if job_rec is not None:
                if job_rec.get("status") != "paused":
                    job_rec["status"] = "running"
                job_rec["progress"] = progress_val
                job_rec["status_text"] = status_text
                if preview_url:
                    job_rec["preview_url"] = preview_url
            ws_manager.broadcast_sync(
                "job.progress",
                {
                    "job_id": task_id,
                    "progress": progress_val,
                    "percent": percent,
                    "status_text": status_text,
                    "preview_url": preview_url,
                },
                owner=owner,
            )
        elif flag == "text":
            if job_rec is not None:
                job_rec["text"] = str(product)
        elif flag == "notice":
            # Something to know about a result that is fine (saved in another folder).
            if job_rec is not None:
                job_rec["notice"] = str(product)
            ws_manager.broadcast_sync(
                "job.notice", {"job_id": task_id, "notice": str(product)}, owner=owner
            )
        elif flag == "audio_chunk":
            # Speech played while it generates: forwarded, not kept.
            ws_manager.broadcast_sync("job.audio", {"job_id": task_id, **product}, owner=owner)
        elif flag == "details":
            if job_rec is not None and isinstance(product, dict):
                job_rec["details"] = product
        elif flag == "results":
            if isinstance(product, dict) and product.get("error"):
                err = product["error"]
                if job_rec is not None:
                    job_rec["status"] = "failed"
                    job_rec["error"] = err
                    job_rec["finished_at"] = time.time()
                ws_manager.broadcast_sync(
                    "job.failed",
                    {"job_id": task_id, "error": err},
                    owner=owner,
                )
            elif (
                not product
                and job_rec is not None
                and not (job_rec.get("text") or job_rec.get("details"))
            ):
                # Stopped before it made anything. The worker is often quicker to say so than
                # the request that stopped it: such a job once read "Done".
                _mark_cancelled(task_id, owner)
            else:
                files = [str(p) for p in (product or []) if p]
                from ruinedfooocus.server.security_policy import grant, owner_key

                # A guest sees (and may reuse) the results of its own jobs.
                for path in files:
                    grant(owner_key(owner), path)
                images = [
                    {
                        "path": path,
                        "filename": Path(path).name,
                        "url": media_file_url(path),
                        "thumbnail_url": media_file_url(path, thumb=True),
                        "kind": media_kind(path),
                    }
                    for path in files
                ]
                duration_ms = None
                seed = _first_seed(files)
                if job_rec is not None:
                    job_rec["status"] = "completed"
                    # The bar stops short while results save; a finished job is full.
                    job_rec["progress"] = 1.0
                    job_rec["status_text"] = "Done"
                    job_rec["images"] = images
                    if size := _picture_size(files):
                        job_rec["width"], job_rec["height"] = size
                    job_rec["seed"] = seed
                    job_rec["finished_at"] = time.time()
                    duration_ms = int((job_rec["finished_at"] - job_rec["created_at"]) * 1000)
                ws_manager.broadcast_sync(
                    "job.completed",
                    {
                        "job_id": task_id,
                        "images": images,
                        "text": job_rec.get("text") if job_rec is not None else None,
                        "details": job_rec.get("details") if job_rec is not None else None,
                        "duration_ms": duration_ms,
                        "seed": seed,
                    },
                    owner=owner,
                )

    global _ON_EVENT
    _ON_EVENT = on_worker_event
    worker.register_event_listener(on_worker_event)
    _LISTENER_INSTALLED = True


def _sampling_choices(shared):
    try:
        samplers, schedulers = shared.performance_settings.sampling_choices()
        return list(samplers), list(schedulers)
    except Exception:
        try:
            from ruinedfooocus.backends.comfy.schedules import ksampler

            return list(ksampler().SAMPLERS), list(ksampler().SCHEDULERS)
        except Exception:
            return (
                ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "uni_pc"],
                ["normal", "karras", "exponential", "sgm_uniform", "simple", "beta"],
            )


def _current_sampling_values(shared):
    from ruinedfooocus.features.models.sampling_table import SAMPLING_FIELDS

    defaults = shared.settings.default_settings
    fallback = shared.performance_settings.default_settings
    return {
        field: defaults.get(field, fallback.get(field))
        for field in SAMPLING_FIELDS
        if defaults.get(field, fallback.get(field)) is not None
    }


def _first_use(shared, checkpoint):
    try:
        from ruinedfooocus.backends.comfy.template_classes import template_for_file
        from ruinedfooocus.core.cache_contract import configured_cache_root
        from ruinedfooocus.features.models.model_tasks import card_bytes, first_use, holds
        from ruinedfooocus.server.routes.models import _small_version

        template = template_for_file(checkpoint)
        if template is None:
            return None
        needs = first_use(
            template,
            shared.path_manager,
            configured_cache_root(shared.path_manager) / "popular",
            fetch=not shared.models.offline,
        )
        # A card that does not hold it: the same model in smaller files, where there is one.
        if needs and holds(card_bytes(), needs["vram_bytes"]) is False:
            needs["small"] = _small_version(template)
        return needs
    except Exception:  # Sizes are guidance; the run still decides what it needs.
        return None


def _sampling_for_workflow(shared, checkpoint, workflow, performance, locale):
    from ruinedfooocus.features.models.sampling_table import build_sampling_table_payload

    samplers, schedulers = _sampling_choices(shared)
    ckpt_path = shared.models.get_file("checkpoints", checkpoint) if checkpoint else None
    metadata = (
        shared.models.get_models_by_path("checkpoints", ckpt_path or checkpoint, fetch=False)
        if checkpoint
        else None
    )
    family = shared.models.get_model_base(metadata) if metadata else "Unknown"
    if family == "Unknown" and checkpoint and ckpt_path is None:
        # Not downloaded yet: the template that ships it names its class.
        from ruinedfooocus.backends.comfy.template_classes import class_for_file

        native = class_for_file(checkpoint)
        family = native or "Unknown"
        if native and not workflow:
            # Its sampling defaults come from that template until the file is here.
            from ruinedfooocus.backends.comfy.template_classes import templates_for

            workflow = next(iter(templates_for(native)), "")
    perf_choices = shared.performance_settings.choices_for_model(family, checkpoint)
    selected_perf = performance or saved_performance(shared, checkpoint)
    if selected_perf not in perf_choices and perf_choices:
        selected_perf = perf_choices[0]
    sampling = build_sampling_table_payload(
        shared.performance_settings,
        selected_perf,
        family,
        checkpoint,
        _current_sampling_values(shared),
        samplers,
        schedulers,
        locale=locale,
        workflow=workflow,
    )
    sampling["hasOverrides"] = (
        selected_perf == shared.performance_settings.CUSTOM_PERFORMANCE
        or any(bool(r.get("canReset")) for r in sampling.get("rows", []))
    )
    return ckpt_path, {
        "family": family,
        "edits_by_instruction": _edits_by_instruction(ckpt_path),
        "performance_choices": perf_choices,
        "selected_performance": selected_perf,
        "sampling": sampling,
        "samplers": samplers,
        "schedulers": schedulers,
    }


def _model_config_payload(
    checkpoint: str, workflow: str = "", performance: str | None = None, locale: str = "en"
):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation.comfy_templates import (
        media_settings as comfy_media_settings,
    )
    from ruinedfooocus.features.generation import speed_loras
    from ruinedfooocus.features.generation import hires_fix
    from ruinedfooocus.features.generation.hires_fix import hires_upscaler_choices
    from ruinedfooocus.features.generation.layered import is_layered_recipe
    from ruinedfooocus.features.generation.template_options import build_model_template_payload
    from ruinedfooocus.features.image_editing import (
        controlnet as cn_mod,
        gligen_layout,
        image_guidance,
        lora_hooks,
        native_control_recipes,
        reference_adapters,
    )
    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.features.image_editing.depth_control import DEPTH_CHOICES, DEPTH_DEFAULTS
    from ruinedfooocus.features.image_editing.guidance_fields import (
        fields_for as guidance_field_list,
    )
    from ruinedfooocus.features.image_processing.native_image_formats import (
        OPTIONS as OUTPUT_FORMATS,
    )
    from ruinedfooocus.features.models import yaml_recipes
    from ruinedfooocus.features.models.component_profiles import (
        component_inventory,
    )
    from ruinedfooocus.features.models.sampling_table import without_cfg

    ckpt_path, sampling_config = _sampling_for_workflow(
        shared, checkpoint, workflow, performance, locale
    )
    family = sampling_config["family"]
    templates = build_model_template_payload(checkpoint, picked=workflow, locale=locale)
    # The model's own sizes (its ComfyUI template first) and the one it recommends.
    resolutions, recommended_resolution, _ = shared.resolution_settings.model_selection(
        family, None, True, checkpoint, shared.performance_settings, workflow=workflow or ""
    )
    recommended_size = shared.resolution_settings.aspect_ratios.get(recommended_resolution)
    uses_cfg = not without_cfg(checkpoint)
    try:
        guidance_caps = image_guidance.capabilities(family)
    except Exception:
        guidance_caps = {}
    pixel_space = not guidance_caps.get("vae_decoding", True)
    is_sdxl = "sdxl" in family.lower() or family in ("Pony", "Illustrious", "NoobAI")

    try:
        control_recipes = list(native_control_recipes.recipes_for_family(family))
    except Exception:
        control_recipes = []

    try:
        lora_hook_caps = lora_hooks.capabilities(family)
        lora_hook_caps["interpolations"] = list(lora_hooks.INTERPOLATIONS)
        if lora_hook_caps.get("model"):
            lora_hook_caps["choices"] = {
                "lora": list(lora_hooks.choices(shared.path_manager, "lora")),
                "checkpoint": list(lora_hooks.choices(shared.path_manager, "checkpoint")),
            }
    except Exception:
        lora_hook_caps = {}

    try:
        ref_modes = list(reference_adapters.modes_for_family(family))
        ref_models = {
            mode: list(reference_adapters.local_choices(shared.path_manager, mode, "model"))
            for mode in ref_modes
            if mode != "none"
        }
        ref_visions = {
            mode: list(reference_adapters.local_choices(shared.path_manager, mode, "vision"))
            for mode in ref_modes
            if mode != "none"
        }
    except Exception:
        ref_modes, ref_models, ref_visions = ["none"], {}, {}

    try:
        from ruinedfooocus.core.model_formats import NATIVE_STATE_DICT_SUFFIXES
        from ruinedfooocus.features.image_editing import native_auxiliary_assets

        gligen_models = list(native_auxiliary_assets.local_choices(shared.path_manager, "gligen"))
        hypernetwork_models = list(
            native_auxiliary_assets.local_choices(shared.path_manager, "hypernetwork")
        )
        from ruinedfooocus.features.image_editing import control_candidates

        cn_seen, cn_models = set(), []
        for root in shared.path_manager.get_model_folders("controlnet"):
            for fname in shared.path_manager.get_model_filenames(
                root, extensions={*NATIVE_STATE_DICT_SUFFIXES, ".gguf"}
            ):
                if fname in cn_seen:
                    continue
                cn_seen.add(fname)
                # Only ControlNets this model's family can use (an SDXL one does
                # nothing for Flux); files the header cannot tell stay listed.
                info = control_candidates.inspect_control(Path(root) / fname)
                if control_candidates.compatibility(info, family) != "incompatible" or not (
                    info.get("families")
                ):
                    cn_models.append(fname)
        cn_settings = cn_mod.load_cnsettings()
        cn_presets = list(cn_settings.keys())
        cn_preset_types = {
            name: str(entry.get("type", "")).lower()
            for name, entry in cn_settings.items()
            if isinstance(entry, dict)
        }
    except Exception:
        cn_presets, cn_models, cn_preset_types = ["None", "Img2Img"], [], {}
        gligen_models, hypernetwork_models = [], []

    guides = _control_guides(ckpt_path or checkpoint, family)

    try:
        guidance_fields = guidance_field_list(family, locale, caps=guidance_caps or None)
    except Exception:
        guidance_fields = []

    try:
        hires_upscalers = list(hires_upscaler_choices())
    except Exception:
        hires_upscalers = ["Latent"]

    layered = False
    if ckpt_path and family == "QwenImage":
        try:
            layered = bool(is_layered_recipe(ckpt_path))
        except Exception:
            layered = False

    components = None
    if ckpt_path:
        try:
            components = component_inventory(
                Path(ckpt_path), family, shared.settings.default_settings, shared.path_manager
            )
        except Exception:
            components = None

    return {
        "checkpoint": checkpoint,
        **sampling_config,
        "uses_cfg": uses_cfg,
        "pixel_space": pixel_space,
        "is_sdxl": is_sdxl,
        "is_layered": layered,
        "seamless": comfy_templates.native_class(checkpoint) in comfy_templates.SEAMLESS_CLASSES,
        "supports_yaml_recipe": family in yaml_recipes.FAMILIES,
        "family_flags": {
            "is_sdxl": is_sdxl,
            "supports_gligen_hypernetwork": family in gligen_layout.FAMILIES,
            "cfg_guidance_modes": list(image_guidance.CFG_GUIDANCE_MODES),
        },
        "templates": templates,
        "resolutions": resolutions,
        "saved_sizes": shared.resolution_settings.saved_sizes(),
        "recommendedResolution": recommended_resolution,
        "recommendedSize": list(recommended_size) if recommended_size else None,
        "image_guidance": guidance_caps,
        "guidance_fields": guidance_fields,
        "control_recipes": control_recipes,
        "control_guides": guides,
        "controlnet_presets": cn_presets,
        "controlnet_preset_types": cn_preset_types,
        "union_types": list(native_control_recipes.union_types()),
        "depth_options": {
            "choices": {key: list(values) for key, values in DEPTH_CHOICES.items()},
            "defaults": DEPTH_DEFAULTS,
            "resolution": {"minimum": 140, "maximum": 2520, "step": 14},
        },
        "output_formats": {
            kind: {"bit_depths": list(depths), "color_spaces": list(spaces)}
            for kind, (depths, spaces) in OUTPUT_FORMATS.items()
        },
        "controlnet_models": cn_models,
        # The ControlNet family of this model (SDXL, Flux, QwenImage...): which
        # catalogue ControlNets fit it.
        "control_family": _control_family(family),
        "lora_hooks": lora_hook_caps,
        "reference_adapter": {
            "modes": ref_modes,
            "models": ref_models,
            "visions": ref_visions,
        },
        "hires_upscalers": hires_upscalers,
        "hires_steps": hires_fix.takes_steps(ckpt_path or checkpoint, workflow),
        "gligen_models": gligen_models,
        "hypernetwork_models": hypernetwork_models,
        "refiner_models": [
            name
            for name in shared.models.get_names("checkpoints")
            if shared.models.get_model_base(
                shared.models.get_models_by_path("checkpoints", name, fetch=False)
            )
            == "SDXLRefiner"
        ]
        if is_sdxl
        else [],
        "components": components,
        # A model not downloaded yet (a new install's default): what Generate fetches
        # first, with the total size and the memory the run needs.
        "first_use": _first_use(shared, checkpoint) if checkpoint and ckpt_path is None else None,
        # Video models: kind, length and frame rate, whether a clip can start from an image.
        "media": comfy_media_settings(ckpt_path, workflow) if ckpt_path else None,
        "speed": speed_loras.for_model(checkpoint, shared.models.get_names("loras")),
    }


def _audiocpp_model_config(checkpoint):
    """Create's settings for an audio.cpp model: prompt/seed (when needed) and
    the request options its audio.cpp spec declares."""
    from ruinedfooocus.backends.audiocpp import models as audiocpp_models
    from ruinedfooocus.features.generation import audiocpp_pipeline

    settings = audiocpp_models.model_settings(audiocpp_pipeline.model_id(checkpoint))
    if settings is None:
        raise HTTPException(404, "This audio.cpp model is not installed.")
    from ruinedfooocus.features.generation.template_options import audiocpp_options

    options = audiocpp_options(settings)
    # The seed control only for models whose spec takes one.
    inputs = (["positive"] if settings.get("needs_prompt", True) else []) + (
        ["seed"] if settings.get("takes_seed") else []
    )
    return {
        "checkpoint": checkpoint,
        "family": settings["family"],
        "uses_cfg": False,
        "pixel_space": False,
        "is_sdxl": False,
        "is_layered": False,
        "supports_yaml_recipe": False,
        "family_flags": {},
        "performance_choices": [],
        "selected_performance": "",
        "templates": {
            "modes": [],
            "mode_labels": [],
            "summary": settings["description"],
            "workflows": [],
            "options": options,
        },
        "resolutions": [],
        "samplers": [],
        "schedulers": [],
        "guidance_fields": [],
        "media": {
            "kind": "audio",
            "template": "",
            "length": None,
            "frame_rate": None,
            "duration": None,
            "inputs": inputs,
            "from_image": False,
            "from_prompt": bool(settings.get("needs_prompt", True)),
            "from_video": False,
            "from_audio": False,
            "needs": [],
            "accepts": [],
        },
        "audiocpp": {
            "streams": bool(settings.get("streams")),
            "task": settings["task"],
            "task_label": settings["task_label"],
            "required": settings["required"],
            "output": settings["output"],
            "dialogue_example": settings.get("dialogue_example"),
            "prompt_hint": settings.get("prompt_hint"),
        },
    }


@router.get("/model-config", dependencies=[Depends(require_auth)])
def get_model_config(
    checkpoint: str = Query(""),
    workflow: str = Query(""),
    performance: str | None = Query(None),
):
    from ruinedfooocus.core.translation_manager import request_locale
    from ruinedfooocus.features.generation import audiocpp_pipeline

    if audiocpp_pipeline.model_id(checkpoint):
        return _audiocpp_model_config(checkpoint)
    try:
        return _model_config_payload(
            checkpoint, workflow=workflow, performance=performance, locale=request_locale()
        )
    except ValueError as error:  # An unsupported model says why.
        raise HTTPException(400, str(error)) from error


@router.put("/model-overrides", dependencies=[Depends(require_owner_mode)])
def update_model_overrides(payload: ModelOverrideRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.translation_manager import request_locale
    from ruinedfooocus.features.models.sampling_table import (
        SAMPLING_FIELDS,
        apply_sampling_table_action,
    )

    samplers, schedulers = _sampling_choices(shared)
    ckpt_path = (
        shared.models.get_file("checkpoints", payload.checkpoint) if payload.checkpoint else None
    )
    metadata = (
        shared.models.get_models_by_path(
            "checkpoints", ckpt_path or payload.checkpoint, fetch=False
        )
        if payload.checkpoint
        else None
    )
    family = shared.models.get_model_base(metadata) if metadata else "Unknown"
    perf = payload.performance or shared.settings.default_settings.get(
        "performance", shared.performance_settings.MODEL_PERFORMANCE
    )
    current_values = _current_sampling_values(shared)
    # What the panel shows under the model's defaults (the workflow's own sampling
    # when it has some): an edit starts from these, not from older saved values.
    _, shown = _sampling_for_workflow(
        shared,
        payload.checkpoint,
        payload.workflow,
        shared.performance_settings.MODEL_PERFORMANCE,
        request_locale(),
    )
    rows = shown["sampling"].get("rows", [])
    visible_fields = {row["key"] for row in rows if row.get("key") in SAMPLING_FIELDS}
    defaults = {
        row["key"]: row["value"]
        for row in rows
        if row.get("key") in SAMPLING_FIELDS and row.get("value") not in (None, "")
    }
    custom = shared.performance_settings.CUSTOM_PERFORMANCE
    own = shared.performance_settings.saved_for(
        shared.settings.default_settings, payload.checkpoint
    )
    if perf != custom or own != custom:
        # Another model's own settings are no start either: one change for FLUX.2 Klein
        # saved Anima's 30 steps and CFG 4 for it, and burnt every edit.
        perf = shared.performance_settings.MODEL_PERFORMANCE
        current_values = {**current_values, **defaults}

    if payload.action == "reset_all":
        model_opts = shared.performance_settings.get_perf_options(
            shared.performance_settings.MODEL_PERFORMANCE, payload.checkpoint, family
        )
        model_opts = {**model_opts, **defaults}
        updated = {k: model_opts[k] for k in SAMPLING_FIELDS if k in model_opts}
        new_selection = shared.performance_settings.MODEL_PERFORMANCE
    else:
        if payload.field not in visible_fields:
            raise HTTPException(
                400, "This sampling setting is unavailable for the selected workflow."
            )
        new_selection, updated = apply_sampling_table_action(
            {"action": payload.action, "field": payload.field, "value": payload.value},
            shared.performance_settings,
            perf,
            family,
            payload.checkpoint,
            current_values,
            samplers,
            schedulers,
            defaults=defaults,
        )

    shared.settings.default_settings["performance"] = new_selection
    # Own settings belong to the model they were made for (see saved_performance).
    shared.settings.default_settings["performance_model"] = payload.checkpoint or ""
    for field in SAMPLING_FIELDS:
        if field in updated and updated[field] is not None:
            shared.settings.default_settings[field] = updated[field]
    shared.settings.save_settings()
    return _model_config_payload(
        payload.checkpoint,
        workflow=payload.workflow,
        performance=new_selection,
        locale=request_locale(),
    )


def saved_performance(shared, checkpoint):
    """The profile's saved performance, when it was set for this model."""
    return shared.performance_settings.saved_for(shared.settings.default_settings, checkpoint)


def _job_sampling(shared, payload, checkpoint, defaults):
    """Performance and sampling values for a job.

    The UI always names a performance. An API caller that sends only some sampling
    values (steps, say) runs as Own settings, the rest taken from the model's own
    workflow: otherwise those values were ignored, or CFG fell back to 7.
    """
    from ruinedfooocus.core.translation_manager import request_locale

    custom = shared.performance_settings.CUSTOM_PERFORMANCE
    given = {
        "custom_steps": payload.steps,
        "cfg": payload.cfg,
        "sampler_name": payload.sampler_name,
        "scheduler": payload.scheduler,
    }
    fallback = {
        "custom_steps": defaults.get("custom_steps", 20),
        "cfg": defaults.get("cfg", 7.0),
        "sampler_name": defaults.get("sampler_name", "euler"),
        "scheduler": defaults.get("scheduler", "normal"),
    }
    explicit = {key: value for key, value in given.items() if value is not None}
    performance = payload.performance
    if performance is None and explicit:
        performance = custom
        try:
            _, config = _sampling_for_workflow(
                shared,
                checkpoint,
                payload.comfy_template or "",
                shared.performance_settings.MODEL_PERFORMANCE,
                request_locale(),
            )
            rows = (config.get("sampling") or {}).get("rows") or []
            fallback |= {
                row["key"]: row["value"]
                for row in rows
                if row.get("key") in fallback and row.get("value") is not None
            }
        except Exception:
            pass  # The profile's own values stay the fallback.
    elif performance is None:
        performance = shared.performance_settings.MODEL_PERFORMANCE
    else:
        settings = shared.performance_settings
        performance = settings.named(performance)
        if performance is None:
            names = [settings.MODEL_PERFORMANCE, custom, *settings.performance_options]
            raise HTTPException(400, f"Unknown performance. Use one of: {', '.join(names)}.")
    return performance, fallback | explicit


@router.get("/depth-models", dependencies=[Depends(require_auth)])
def list_depth_models():
    """Installed Lotus depth checkpoints and SD VAEs for depth ControlNet."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.image_editing import lotus_depth

    return {
        "lotus_models": sorted(lotus_depth.local_models(shared.path_manager)),
        "lotus_vaes": sorted(lotus_depth.local_vaes(shared.path_manager)),
    }


@router.get("/png-presets", dependencies=[Depends(require_auth)])
def list_png_presets():
    """Saved-settings PNGs: name, path and thumbnail."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation import png_preset
    from ruinedfooocus.integrations.media_paths import media_file_url

    return {
        "presets": [
            {"name": name, "path": path, "thumbnail_url": media_file_url(path, thumb=True)}
            for name, path in png_preset.presets(shared.path_manager)
        ],
        "preset_mode": int(shared.settings.default_settings.get("preset_mode", 7)),
    }


@router.get("/defaults", dependencies=[Depends(require_owner_mode)])
def get_generation_defaults():
    import ruinedfooocus.app.state as shared

    return {"defaults": dict(shared.settings.default_settings)}


@router.put("/defaults", dependencies=[Depends(require_owner_mode)])
def save_generation_defaults(payload: GenerationDefaultsUpdate):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.settings_validation import refuse_unknown, validate_settings

    # Never save prompt text into defaults.
    disallowed = {"prompt", "negative_prompt", "negative"}
    cleaned = {k: v for k, v in payload.values.items() if k not in disallowed}
    merged = dict(shared.settings.default_settings)
    merged.update(cleaned)
    try:
        refuse_unknown(cleaned, shared.settings.default_settings)
        validated = validate_settings(merged)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    shared.settings.default_settings.update(validated)
    shared.settings.save_settings()
    return {"saved": True, "defaults": dict(shared.settings.default_settings)}


def _load_pil(path_str: str):
    from PIL import Image

    from ruinedfooocus.server.routes.media import _resolve_allowed_file

    # Only app media (outputs, uploads, model previews) can be read.
    p = _resolve_allowed_file(path_str)
    try:
        with Image.open(p) as img:
            img.load()
            return img.copy()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise HTTPException(400, f"{p.name} is not a picture RF can read.") from error


def _check_audiocpp_job(model_ref, gen_data):
    """Reject an audio.cpp job that cannot run before it is queued: unknown model,
    missing required options, values outside the spec, and file options outside the
    allowed folders (the server reads those paths from disk)."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.backends.audiocpp import models as audiocpp_models
    from ruinedfooocus.features.generation import audiocpp_pipeline, comfy_templates
    from ruinedfooocus.server.routes.media import _resolve_allowed_file

    from ruinedfooocus.backends.audiocpp import server as audiocpp_server

    model_ref, _ = audiocpp_server.resolve_server_id(model_ref)
    allow_downloads = not shared.models.offline
    problems = audiocpp_models.eligibility(model_ref, allow_downloads=allow_downloads)
    if problems:
        raise HTTPException(400, " ".join(problems))
    settings = audiocpp_models.model_settings(model_ref)
    groups = gen_data.get(comfy_templates.OPTIONS_KEY) or {}
    chosen = dict(groups.get(audiocpp_pipeline.REQUEST_GROUP) or {})
    # audio.cpp's spec marks the transcript optional, yet these models refuse a
    # reference recording without it, after loading. Say so before queuing.
    family = settings["family_id"]
    if (
        family in audiocpp_models.NEEDS_REFERENCE_TEXT
        and settings["source"] == "voice"
        and gen_data.get("media_audio_path")
        and not chosen.get(audiocpp_models.WITHOUT_REFERENCE_TEXT.get(family))
        and not any(chosen.get(name) for name in ("multi_reference_cond", "voice_samples"))
        and any(option["name"] == "reference_text" for option in settings["options"])
        and not str(chosen.get("reference_text") or "").strip()
    ):
        raise HTTPException(
            400,
            "This model needs the words spoken in the reference recording: "
            "fill in 'Reference transcript'.",
        )

    def resolve(option, raw):
        # A file the server reads from disk: inside the allowed folders, still there
        # (a reused file may have been deleted) and, for data files, the right type.
        try:
            path = _resolve_allowed_file(str(raw))
        except HTTPException as error:
            name = Path(str(raw)).name or str(raw)
            reason = "is outside the folders RF may read" if error.status_code == 403 else "is gone"
            raise HTTPException(
                400, f"The file for '{option['label']}' ({name}) {reason}; pick or upload it again."
            ) from error
        if option.get("purpose") == "data":
            problem = audiocpp_models.data_file_problem(path, option["accept"])
            if problem:
                raise HTTPException(400, f"'{option['label']}': {problem}")
        return str(path)

    for option in settings["options"]:
        value = chosen.get(option["name"])
        if option["kind"] == "SPEAKERS" and value not in (None, "", []):
            # One recording per speaker, in order; an empty slot stays empty.
            slots = value if isinstance(value, list) else str(value).split(",")
            if len(slots) > int(option.get("max_items") or 4):
                raise HTTPException(
                    400,
                    f"'{option['label']}' takes at most {option.get('max_items') or 4} speakers.",
                )
            from ruinedfooocus.backends.audiocpp import preset_voices

            def slot_value(slot, option=option):
                slot = str(slot).strip()
                if preset_voices.is_preset(slot):
                    try:
                        preset_voices.check(slot)
                    except ValueError as error:
                        raise HTTPException(400, str(error)) from error
                    return slot
                return resolve(option, slot) if slot else ""

            resolved = [slot_value(slot) for slot in slots]
            if any("," in path for path in resolved):
                raise HTTPException(
                    400, f"'{option['label']}': a file name with a comma cannot be sent; rename it."
                )
            chosen[option["name"]] = ",".join(resolved)
            continue
        if option["kind"] == "VOICE_PAIRS" and value not in (None, "", []):
            try:
                pairs = json.loads(value) if isinstance(value, str) else list(value)
            except ValueError as error:
                raise HTTPException(400, f"'{option['label']}' is not a list of voices.") from error
            if not isinstance(pairs, list) or len(pairs) > int(option.get("max_items") or 4):
                raise HTTPException(
                    400, f"'{option['label']}' takes at most {option.get('max_items') or 4} voices."
                )
            from ruinedfooocus.backends.audiocpp import preset_voices

            checked = []
            for pair in pairs:
                if not isinstance(pair, dict) or not str(pair.get("audio") or "").strip():
                    continue
                audio = str(pair["audio"]).strip()
                if preset_voices.is_preset(audio):
                    try:
                        preset_voices.check(audio)
                    except ValueError as error:
                        raise HTTPException(400, str(error)) from error
                else:
                    audio = resolve(option, audio)
                checked.append({"audio": audio, "text": str(pair.get("text") or "")})
            chosen[option["name"]] = json.dumps(checked) if checked else None
            continue
        if option["kind"] != "FILE" or value in (None, "", []):
            continue
        if option.get("list"):
            items = value if isinstance(value, list) else str(value).splitlines()
            chosen[option["name"]] = [resolve(option, item) for item in items if str(item).strip()]
        else:
            chosen[option["name"]] = resolve(option, value)
    if chosen:
        gen_data[comfy_templates.OPTIONS_KEY] = {
            **groups,
            audiocpp_pipeline.REQUEST_GROUP: chosen,
        }

    # A picture sent with the job (Chat, MCP, the API, Reuse) is a talking video's
    # portrait when the model takes one and none was picked.
    names = {option["name"] for option in settings["options"]}
    if (
        gen_data.get("media_image_path")
        and "reference_image_file" in names
        and not (chosen.get("reference_image_file") or chosen.get("reference_video_file"))
    ):
        chosen["reference_image_file"] = str(gen_data["media_image_path"])
        gen_data[comfy_templates.OPTIONS_KEY] = {
            **groups,
            audiocpp_pipeline.REQUEST_GROUP: chosen,
        }

    def present(group):
        return {
            key: value
            for key, value in (groups.get(group) or {}).items()
            if value is not None and value != ""
        }

    problems = audiocpp_models.validate(
        model_ref,
        {key: value for key, value in chosen.items() if value is not None and value != ""},
        present(audiocpp_pipeline.SESSION_GROUP),
        present(audiocpp_pipeline.ADAPTER_GROUP),
        allow_downloads=allow_downloads,
    )
    if settings["text"] == "transcript" and not str(gen_data.get("prompt") or "").strip():
        problems.append("Enter the transcript to align.")
    # A list of speaker voices (Fish Audio S2) is the voice to clone.
    speaker_voices = any(
        chosen.get(option["name"])
        for option in settings["options"]
        if option["kind"] in ("SPEAKERS", "VOICE_PAIRS")
    )
    if (
        settings["source"]
        and not speaker_voices
        and not (gen_data.get("media_audio_path") or gen_data.get("media_video_path"))
    ):
        problems.append(f"{settings['task_label']} needs an audio or video source.")
    if settings["needs_voice_ref"] and not gen_data.get("media_voice_path"):
        problems.append(f"{settings['task_label']} needs a target voice clip.")
    if problems:
        raise HTTPException(400, " ".join(problems))


def _check_end_picture(shared, payload, checkpoint):
    """400 for a first and last picture the model or the chosen workflow cannot use."""
    if not (payload.media_image or payload.media_end_image) or payload.comfy_as_is:
        return
    from ruinedfooocus.features.generation import comfy_templates

    path = shared.models.get_file("checkpoints", checkpoint) if checkpoint else None
    settings = comfy_templates.media_settings(path, payload.comfy_template) if path else None
    problem = comfy_templates.end_image_problem(
        settings, bool(payload.media_image), bool(payload.media_end_image)
    )
    if problem:
        raise HTTPException(400, problem)


def _video_canvas(shared, checkpoint, payload):
    """(width, height) a video model's own workflow uses, for a job that names no size;
    None for other models. The saved size is Create's image size: Chat's videos came out
    1024x1024, the wrong shape and a third slower than Wan 2.2's 1280x704."""
    from ruinedfooocus.features.generation import comfy_templates

    try:
        path = shared.models.get_file("checkpoints", checkpoint)
        if path is None or comfy_templates.model_kind(path) != "video":
            return None
        template = payload.comfy_template or comfy_templates.template_for(path)
        canvas = comfy_templates.template_canvas(template)
    except Exception:  # No template data: the saved size, as before.
        return None
    if not canvas:
        return None
    try:
        return _shape_of(payload.media_image, *canvas[:2])
    except Exception as error:  # An unreadable picture fails later, with its reason.
        print(f"The start picture's size was not read: {error}")
        return canvas[:2]


def _shape_of(picture, width, height):
    """As many pixels in the shape of the start picture: a square one lost its head and
    feet in a wide video."""
    if not picture:
        return width, height
    with_size = _load_pil(picture).size
    ratio = min(3.0, max(1 / 3, with_size[0] / with_size[1]))
    if abs(ratio / (width / height) - 1) < 0.05:
        return width, height
    across = (width * height * ratio) ** 0.5
    return tuple(max(32, round(side / 32) * 32) for side in (across, across / ratio))


def _edits_by_instruction(path) -> bool:
    """Whether the Editor offers this model a strength of its own and painted edits."""
    from ruinedfooocus.features.generation import comfy_templates

    try:
        return bool(path and comfy_templates.instruction_edit_template_for(path))
    except Exception:  # Without template data the page shows the plain controls.
        return False


def _check_names(payload, shared):
    """Refuse a sampler, scheduler or LoRA this installation does not have, by name: an
    unknown sampler was replaced without a word and an unknown LoRA answered a bare 500."""
    import difflib

    for lora in payload.loras:
        if lora.name in ("", "None") or shared.models.get_file("loras", lora.name) is not None:
            continue
        installed = [str(name) for name in shared.models.get_names("loras")]
        if lora.name in installed:
            continue
        near = difflib.get_close_matches(lora.name, installed, n=1)
        hint = f" Did you mean {near[0]}?" if near else ""
        raise HTTPException(400, f"The LoRA {lora.name} is not installed.{hint}")
    try:
        samplers, schedulers = shared.performance_settings.sampling_choices()
    except Exception:  # ComfyUI is not importable here: its own check decides.
        return
    for field, value, known in (
        ("sampler_name", payload.sampler_name, samplers),
        ("scheduler", payload.scheduler, schedulers),
    ):
        if value and value not in known:
            near = difflib.get_close_matches(value, known, n=1)
            hint = f"Did you mean {near[0]}?" if near else f"Known: {', '.join(known)}."
            raise HTTPException(400, f"Unknown {field} '{value}'. {hint}")


def _draw_from_references(gen_data, payload):
    """Reference images go to the model's own edit workflow, after an input image if there
    is one. Text to image, which Automatic ran, never looked at them."""
    from ruinedfooocus.features.generation import comfy_templates

    if payload.comfy_template or payload.cn_selection not in (None, "", "None"):
        # A picked workflow or a ControlNet decides what it does with the pictures.
        if gen_data.get("input_image") is None:
            gen_data["input_image"], *rest = gen_data["reference_images"]
            gen_data["reference_images"] = rest
        return
    pictures = gen_data["reference_images"]
    if gen_data.get("input_image") is not None:
        pictures = [gen_data["input_image"], *pictures]
    if not comfy_templates.edit_template_for(gen_data["base_model_name"], len(pictures)):
        raise HTTPException(
            400,
            "This model can't read reference images. Choose one that edits pictures, "
            "such as FLUX.2 Klein, or add the picture under Image to image.",
        )
    gen_data["input_image"], *gen_data["reference_images"] = pictures
    gen_data["controlnet"] = {"type": "edit"}
    for key in ("cn_selection", "cn_type", "cn_strength"):
        gen_data.pop(key, None)


def job_settings(payload: GenerationJobRequest):
    """A Create job's settings from the request and the saved defaults."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation import comfy_templates

    defaults = dict(shared.settings.default_settings)
    from ruinedfooocus.server.routes.system import _default_checkpoint

    checkpoint = payload.checkpoint or _default_checkpoint(shared, defaults) or ""
    from ruinedfooocus.features.generation import audiocpp_pipeline

    audio_model = audiocpp_pipeline.model_id(checkpoint)
    from ruinedfooocus.features.generation import mesh_tools_pipeline

    mesh_tool = mesh_tools_pipeline.tool(checkpoint)
    if not audio_model and not mesh_tool:
        _check_names(payload, shared)
    if audio_model or mesh_tool:
        # An audio.cpp model or a mesh tool is not a ComfyUI checkpoint: the job
        # carries it apart.
        checkpoint = defaults.get("base_model") or ""
    if not checkpoint:
        names = shared.models.get_names("checkpoints")
        if names:
            checkpoint = names[0]
    # audio.cpp and mesh-tool jobs run without any image model installed.
    if not checkpoint and not audio_model and not mesh_tool:
        raise HTTPException(400, "No image checkpoint is selected or installed.")

    canvas = (
        _video_canvas(shared, checkpoint, payload)
        if not (payload.width or payload.height or audio_model or mesh_tool)
        else None
    )
    width, height = canvas or (
        payload.width or defaults.get("custom_width") or 1024,
        payload.height or defaults.get("custom_height") or 1024,
    )
    # A named size the worker knows keeps its label; anything else is the exact
    # width and height sent with it.
    resolutions = shared.resolution_settings
    aspect = payload.aspect_ratio
    if aspect not in resolutions.aspect_ratios:
        aspect = resolutions.CUSTOM_RESOLUTION
    performance, sampling = _job_sampling(shared, payload, checkpoint, defaults)

    gen_data = {
        "task_type": "process",
        "prompt": payload.prompt,
        "negative": payload.negative_prompt,
        "base_model_name": checkpoint,
        "aspect_ratios_selection": aspect,
        "custom_width": width,
        "custom_height": height,
        "width": width,
        "height": height,
        "performance_selection": performance,
        **sampling,
        "clip_skip": payload.clip_skip or defaults.get("clip_skip", 1),
        "seed": payload.seed,
        "seed_random": payload.random_seed,
        "image_number": payload.image_number,
        "generate_forever": payload.image_number == 0,
        "style_selection": list(payload.styles),
        "loras": [[lora.name, f"{lora.strength} - {lora.name}"] for lora in payload.loras],
        "lora_places": {
            lora.name: {"place": lora.place, "prompt": lora.prompt.strip()}
            for lora in payload.loras
            if lora.place
        },
        "lora_own_clothes": [lora.name for lora in payload.loras if lora.own_clothes],
        "automatic_upscale": payload.automatic_upscale,
        "automatic_upscale_target": payload.automatic_upscale_target,
        "auto_negative": payload.auto_negative,
        "random_prompt": payload.random_prompt.model_dump(exclude_none=True)
        if payload.random_prompt
        else None,
        audiocpp_pipeline.MODEL_KEY: audio_model,
        mesh_tools_pipeline.KEY: mesh_tool,
        "stream_audio": bool(payload.stream_audio and audio_model),
        comfy_templates.WORKFLOW_KEY: payload.comfy_template,
        # Run the chosen workflow as ComfyUI ships it (the Editor's video, audio and
        # 3D tools), with its own models.
        comfy_templates.AS_IS_KEY: bool(payload.comfy_template and payload.comfy_as_is),
        comfy_templates.OPTIONS_KEY: payload.comfy_template_options,
        "cn_selection": payload.cn_selection or "None",
        "hires_enabled": payload.hires_enabled,
        "face_detail": payload.face_detail,
        comfy_templates.SEAMLESS_KEY: None if payload.hires_enabled else payload.seamless,
    }
    from ruinedfooocus.server.security_policy import CURRENT_GUEST

    guest, own_fields = CURRENT_GUEST.get() is not None, frozenset(gen_data)
    if payload.hires_enabled:
        if payload.hires_scale is not None:
            gen_data["hires_scale"] = payload.hires_scale
        if payload.hires_upscaler is not None:
            gen_data["hires_upscaler"] = payload.hires_upscaler
        if payload.hires_upscale_method is not None:
            gen_data["hires_upscale_method"] = payload.hires_upscale_method
        if payload.hires_steps is not None:
            gen_data["hires_steps"] = payload.hires_steps
        if payload.hires_denoise is not None:
            gen_data["hires_denoise"] = payload.hires_denoise
        if payload.hires_seed is not None:
            gen_data["hires_seed"] = payload.hires_seed

    if payload.video_length is not None:
        gen_data[comfy_templates.LENGTH_KEY] = payload.video_length
    if payload.video_frame_rate is not None:
        gen_data[comfy_templates.FRAME_RATE_KEY] = payload.video_frame_rate
    if payload.audio_duration is not None:
        gen_data[comfy_templates.AUDIO_DURATION_KEY] = payload.audio_duration
    if payload.media_image:
        # The first frame of a video or 3D input image; not an image tool, so no ControlNet settings.
        gen_data["input_image"] = _load_pil(payload.media_image)
        gen_data["media_image_path"] = payload.media_image  # Saved, so Reuse restores it.
    if payload.media_end_image:
        gen_data[comfy_templates.END_IMAGE_KEY] = _load_pil(payload.media_end_image)
        gen_data["media_end_image_path"] = payload.media_end_image
    if payload.media_video:
        from ruinedfooocus.server.routes.media import _resolve_allowed_file

        gen_data["media_video_path"] = str(_resolve_allowed_file(payload.media_video))
    if payload.media_audio:
        from ruinedfooocus.server.routes.media import _resolve_allowed_file

        gen_data["media_audio_path"] = str(_resolve_allowed_file(payload.media_audio))
    if payload.media_voice:
        from ruinedfooocus.server.routes.media import _resolve_allowed_file

        gen_data["media_voice_path"] = str(_resolve_allowed_file(payload.media_voice))
    if payload.media_model:
        from ruinedfooocus.server.routes.media import _resolve_allowed_file

        gen_data["media_model_path"] = str(_resolve_allowed_file(payload.media_model))
    if audio_model:
        _check_audiocpp_job(audio_model, gen_data)
    if mesh_tool:
        if not gen_data.get("media_model_path"):
            raise HTTPException(400, "Choose a 3D model to process first.")
        allowed = mesh_tools_pipeline.source_suffixes(mesh_tool)
        if Path(gen_data["media_model_path"]).suffix.lower() not in allowed:
            raise HTTPException(
                400, f"Choose a mesh in one of these formats: {', '.join(allowed)}."
            )
    if payload.output_format:
        gen_data["output_format"] = payload.output_format
    for key in ("output_bit_depth", "output_color_space", "output_crf"):
        if getattr(payload, key) is not None:
            gen_data[key] = getattr(payload, key)
    if payload.automatic_upscale_factor is not None:
        from ruinedfooocus.features.generation import automatic_upscale as upscale

        selection = upscale.ALIASES.get(payload.automatic_upscale, payload.automatic_upscale)
        # A registered preset knows its factor before its file is downloaded.
        if selection in upscale.PRESETS:
            native_scale = upscale.PRESETS[selection][1]
        else:
            try:
                native_scale = upscale.scale_for(selection)
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
        if native_scale != payload.automatic_upscale_factor:
            raise HTTPException(400, "The selected upscaler does not enlarge by the chosen factor.")
    if payload.image_component_overrides is not None:
        gen_data["image_component_overrides"] = payload.image_component_overrides
    if payload.model_recipe_path:
        gen_data["model_recipe_path"] = payload.model_recipe_path
    if payload.qwen_layer_count is not None:
        gen_data["qwen_layer_count"] = payload.qwen_layer_count
    if payload.qwen_layer_source:
        # Layers keep transparency, so the source keeps its alpha.
        gen_data["qwen_layer_source"] = _load_pil(payload.qwen_layer_source).convert("RGBA")

    if payload.reference_images:
        gen_data["reference_images"] = [_load_pil(p) for p in payload.reference_images]

    if payload.img2img_image:
        gen_data["input_image"] = _load_pil(payload.img2img_image)
        if not payload.cn_selection or payload.cn_selection == "None":
            gen_data["cn_selection"] = "Img2Img"
        else:
            gen_data["cn_selection"] = payload.cn_selection
        gen_data["cn_type"] = payload.cn_type or "Img2Img"
        if payload.img2img_strength is not None:
            gen_data["cn_strength"] = payload.img2img_strength

    if gen_data.get("reference_images") and not payload.controlnet:
        _draw_from_references(gen_data, payload)

    if gen_data.get("cn_selection") == "Custom...":
        gen_data.setdefault("cn_type", payload.cn_type or "Img2Img")
        # Canny thresholds are fractions (ComfyUI's Canny node takes 0.01–0.99).
        gen_data.setdefault("cn_edge_low", 0.2)
        gen_data.setdefault("cn_edge_high", 0.8)
        gen_data.setdefault("cn_upscale", "Off")
        gen_data.setdefault("cn_start", 0.0)
        gen_data.setdefault("cn_stop", 1.0)
        gen_data.setdefault("cn_strength", 1.0)

    if payload.cn_type and payload.cn_type != "None":
        gen_data["cn_type"] = payload.cn_type
    if payload.cn_model:
        gen_data["cn_model"] = payload.cn_model
    if payload.cn_strength is not None:
        gen_data["cn_strength"] = payload.cn_strength
    if payload.cn_start is not None:
        gen_data["cn_start"] = payload.cn_start
    if payload.cn_stop is not None:
        gen_data["cn_stop"] = payload.cn_stop
    if payload.cn_depth_preprocess:
        gen_data["cn_depth_preprocess"] = payload.cn_depth_preprocess
    if payload.cn_depth_model:
        gen_data["cn_depth_model"] = payload.cn_depth_model
    if payload.control_recipe:
        gen_data["control_recipe"] = payload.control_recipe

    for block in (
        payload.scheduled_lora,
        payload.controlnet,
        payload.guidance,
        payload.reference_adapter,
        payload.sdxl_refiner,
        payload.gligen,
        payload.hypernetwork,
    ):
        for k, v in (block or {}).items():
            if guest and (k in own_fields or k.endswith("_path")):
                # The job's model, workflow and files have fields of their own, which are
                # checked: a guest must not reach the owner's files through a block.
                raise HTTPException(403, f"Guests can't send '{k}'.")
            # Images and masks arrive as app media paths.
            if k.endswith(("_image", "_mask")) and isinstance(v, str) and v:
                gen_data[k] = _load_pil(v)
            elif not k.startswith("_"):
                gen_data[k] = v

    if payload.extra:
        for k, v in payload.extra.items():
            if not k.startswith("_"):
                gen_data[k] = v
    return gen_data


@router.post("/route", dependencies=[Depends(require_auth)])
def preview_generation_route(payload: GenerationJobRequest):
    """Which ComfyUI workflow a Create job would run, by the same rules a job uses
    (the selected workflow, else Automatic's pick from the model, its inputs and
    controls), without running it: {"template", "mode", "reason"}."""
    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.core.translation_manager import request_locale
    from ruinedfooocus.features.generation.template_options import (
        build_model_template_payload,
        mode_label,
    )

    from ruinedfooocus.app import async_worker as worker

    try:
        # The same preparation a queued job gets (its model file and plan), then
        # the same routing.
        gen_data = worker.capture_image_data(job_settings(payload))
        route = comfy_templates._candidate(gen_data)
    except (ValueError, KeyError, OSError) as error:
        return {"template": None, "mode": None, "reason": str(error)}
    if isinstance(route, str):
        return {"template": None, "mode": None, "reason": route}
    template = route[0]
    modes = {
        found: mode
        for mode, found in comfy_templates.mode_templates(gen_data.get("base_model_name") or "")
    }
    mode = modes.get(template)
    # A route can pick a template with no controls or one outside the default
    # mode list (e.g. a different number of references). Return its exact rows.
    fields = None
    if comfy_templates.safe_template_kind(template) in ("audio", "video", "3d"):
        fields = comfy_templates.media_fields(template)
    import ruinedfooocus.app.state as shared

    _, sampling_config = _sampling_for_workflow(
        shared, gen_data["base_model_name"], template, payload.performance, request_locale()
    )
    return {
        "template": template,
        "options": build_model_template_payload("", picked=template)["options"],
        "media_fields": fields,
        "sampling": sampling_config["sampling"],
        "mode": mode_label(mode, request_locale()) if mode else None,
        "reason": None,
    }


@router.post("/jobs", dependencies=[Depends(require_auth)])
def submit_generation_job(payload: GenerationJobRequest, request: Request):
    _refuse_guest_job(payload)
    return submit_job(payload, current_request_owner(request))


def _picture_size(files) -> tuple[int, int] | None:
    """The size of a job's one picture: a model may draw another one than was asked for."""
    from PIL import Image

    if len(files) != 1:
        return None
    try:
        with Image.open(files[0]) as picture:
            return picture.size
    except (OSError, ValueError):  # A video, a sound or a 3D model.
        return None


def _first_seed(files) -> int | None:
    """The seed saved with a job's first picture (Create's "use last seed"); a
    batch's preview grid has none and is skipped."""
    from ruinedfooocus.features.gallery.imagebrowser import format_metadata, get_png_metadata

    for path in files:
        target = Path(path)
        if target.suffix.lower() != ".png" or target.name.startswith("preview-"):
            continue
        try:
            settings = format_metadata(get_png_metadata(str(target))).get("Settings") or {}
            seed = settings.get("Seed")
            return int(seed) if seed not in (None, "") else None
        except Exception:  # No readable metadata: no seed to offer.
            return None
    return None


def _prune_job_records(limit=128) -> None:
    """Keep the newest ``limit`` records; only finished jobs are dropped."""
    with _JOBS_LOCK:
        while len(_JOBS) > limit:
            oldest = next((jid for jid, rec in _JOBS.items() if rec["status"] in _FINAL), None)
            if oldest is None:
                return
            _JOBS.pop(oldest, None)


def _cancel_owner(job_id, owner):
    """Whose job to cancel: the record's owner when the caller may see it (the
    local owner stopping a guest's job), else the caller."""
    with _JOBS_LOCK:
        rec = _JOBS.get(job_id)
    if rec is not None and (rec.get("owner") == owner or _sees_all_jobs(owner)):
        return rec.get("owner") or owner
    return owner


def _mark_cancelled(job_id, owner) -> None:
    """Record and announce a cancel once; a finished job keeps its own state."""
    with _JOBS_LOCK:
        rec = _JOBS.get(job_id)
        if rec is None or rec["status"] in _FINAL:
            return
        rec["status"] = "cancelled"
        rec["finished_at"] = time.time()
    ws_manager.broadcast_sync("job.cancelled", {"job_id": job_id}, owner=owner)


def _sees_all_jobs(owner) -> bool:
    """The owner sees every job, in a browser, the desktop app or signed in: one that an API
    client started holds the same graphics card. A guest (also an anonymous one on a
    --guest server, whose session looks local) sees only its own."""
    from ruinedfooocus.server.security_policy import CURRENT_GUEST

    return owner[0] in ("ui", "ui-login") and CURRENT_GUEST.get() is None


def _refuse_guest_job(payload: GenerationJobRequest) -> None:
    """Guests make images, as their page offers: no video, 3D or audio models, media
    inputs or free-form settings, whatever a client sends."""
    from ruinedfooocus.server.security_policy import CURRENT_GUEST

    if CURRENT_GUEST.get() is None:
        return
    if payload.extra:
        raise HTTPException(403, "Guests can't send extra settings.")
    if any(
        getattr(payload, field, None)
        for field in ("media_video", "media_audio", "media_voice", "media_model")
    ):
        raise HTTPException(403, "Guests can make images only.")
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation import audiocpp_pipeline, comfy_templates
    from ruinedfooocus.features.models.model_media import file_media

    if payload.comfy_template and comfy_templates.safe_template_kind(payload.comfy_template) in (
        "video",
        "audio",
        "3d",
    ):
        raise HTTPException(403, "Guests can make images only.")
    name = payload.checkpoint or ""
    if audiocpp_pipeline.model_id(name) is not None:
        raise HTTPException(403, "Guests can make images only.")
    path = shared.models.get_file("checkpoints", name) if name else None
    if path is not None and file_media(path) != "images":
        raise HTTPException(403, "Guests can make images only.")


def _shown_size(models, checkpoint, width, height):
    """The size the queue shows; none for sound and 3D models, which have no picture size."""
    from ruinedfooocus.features.generation import comfy_templates

    if ":" in checkpoint:  # audio.cpp and 3D tools name themselves "engine:model".
        return 0, 0
    path = models.get_file("checkpoints", checkpoint)
    if path is not None and comfy_templates.model_kind(path) in ("audio", "3d"):
        return 0, 0
    return width, height


def submit_job(payload: GenerationJobRequest, owner) -> dict:
    """Queue one generation job for owner: the route, and Chat's media tools."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app import async_worker as worker

    _ensure_ws_listener()
    gen_data = job_settings(payload)
    _check_end_picture(shared, payload, gen_data["base_model_name"])
    checkpoint, width, height = gen_data["base_model_name"], gen_data["width"], gen_data["height"]
    from ruinedfooocus.features.generation import audiocpp_pipeline

    if gen_data.get(audiocpp_pipeline.MODEL_KEY):
        # The model the job runs, so its result shows in the Audio workspace.
        checkpoint = audiocpp_pipeline.PREFIX + gen_data[audiocpp_pipeline.MODEL_KEY]
    from ruinedfooocus.features.generation import mesh_tools_pipeline

    if gen_data.get(mesh_tools_pipeline.KEY):
        checkpoint = mesh_tools_pipeline.PREFIX + gen_data[mesh_tools_pipeline.KEY]
    if payload.preset_selection:
        from ruinedfooocus.features.generation import png_preset

        try:
            gen_data = png_preset.apply(
                gen_data,
                payload.preset_selection,
                models=shared.models,
                settings=shared.settings.default_settings,
                preset_mode=payload.preset_mode
                or int(shared.settings.default_settings.get("preset_mode", 7)),
            )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        gen_data["preset_selection"] = payload.preset_selection
        if gen_data.get(audiocpp_pipeline.MODEL_KEY):
            # A saved preset may carry options this model no longer has.
            _check_audiocpp_job(gen_data[audiocpp_pipeline.MODEL_KEY], gen_data)

    # Prompts separated by a line of --- make one batch, one prompt after another.
    from ruinedfooocus.features.prompting.prompt_processing import get_promptlist

    prompts = get_promptlist(gen_data) if gen_data.get("prompt") else [""]
    gen_data["image_total"] = len(prompts) * max(int(gen_data.get("image_number") or 1), 1)
    gen_data["prompt"] = prompts[0] if len(prompts) == 1 else prompts

    from ruinedfooocus.app.resource_lifecycle import _REQUEST_OWNER

    width, height = _shown_size(shared.models, checkpoint, width, height)
    record = _new_record(
        None,
        owner,
        prompt=payload.prompt,
        checkpoint=checkpoint,
        origin=payload.origin or "api",
        width=width,
        height=height,
        image_number=payload.image_number,
    )
    token = _REQUEST_OWNER.set(owner)
    # The record exists, and job.queued is sent, before any event of the job can
    # arrive: a job that fails at once (offline, a missing file) still ends failed,
    # and the UI hears job.queued first. Listeners wait on this lock, never the
    # other way round, and the queue calls them outside its own lock.
    try:
        with _JOBS_LOCK:
            task_id = worker.add_task(gen_data)
            record["job_id"] = task_id
            _JOBS[task_id] = record
            _prune_job_records()
            _announce_queued(record)
            early = _EARLY.pop(task_id, ())
            reply = {k: v for k, v in record.items() if k != "owner"}
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(429, str(error)) from error
    finally:
        _REQUEST_OWNER.reset(token)
    if early and _ON_EVENT is not None:
        for flag, product, event_owner in early:
            _ON_EVENT(task_id, flag, product, event_owner)
        with _JOBS_LOCK:
            reply = {k: v for k, v in record.items() if k != "owner"}
    return reply


def _new_record(job_id, owner, **facts):
    """What the Queue and GET /jobs show of a job, before it runs."""
    return {
        "job_id": job_id,
        "status": "queued",
        **facts,
        "progress": 0.0,
        "status_text": "Queued",
        "preview_url": None,
        "images": [],
        "text": None,
        "details": None,
        "error": None,
        "created_at": time.time(),
        "finished_at": None,
        "owner": owner,
    }


def _announce_queued(record):
    told = ("job_id", "checkpoint", "prompt", "origin", "width", "height")
    ws_manager.broadcast_sync(
        "job.queued", {key: record[key] for key in told}, owner=record["owner"]
    )


@contextmanager
def listed_job(job, *, origin, prompt="", checkpoint="", width=0, height=0):
    """Show an internal job (an Editor run) in the Queue while the block waits for it, with
    its progress and Stop, like a job of the Images page. Put the result's files into the
    list it yields."""
    task_id, files = getattr(job, "task_id", None), []
    if task_id is None:
        yield files
        return
    _ensure_ws_listener()
    owner = job.owner
    record = _new_record(
        task_id,
        owner,
        prompt=prompt,
        checkpoint=checkpoint,
        origin=origin,
        width=width,
        height=height,
        image_number=1,
    )
    with _JOBS_LOCK:
        _JOBS[task_id] = record
        _EARLY.pop(task_id, None)
        _prune_job_records()
    _announce_queued(record)
    job.listed = True
    try:
        yield files
    except Exception as error:
        # Stop wakes this request before it marks the job itself: not a failure.
        if str(error) in ("Request cancelled.", "Generation stopped."):
            _mark_cancelled(task_id, owner)
        else:
            _ON_EVENT(task_id, "results", {"error": str(error)}, owner)
        raise
    _ON_EVENT(task_id, "results", files, owner)


def was_stopped(job) -> bool:
    """Whether the user ended this listed job."""
    with _JOBS_LOCK:
        return (_JOBS.get(getattr(job, "task_id", None)) or {}).get("status") == "cancelled"


@router.get("/jobs", dependencies=[Depends(require_auth)])
def list_generation_jobs(request: Request):
    owner = current_request_owner(request)
    with _JOBS_LOCK:
        items = [
            {k: v for k, v in rec.items() if k != "owner"}
            for rec in reversed(_JOBS.values())
            if rec.get("owner") == owner or _sees_all_jobs(owner)
        ]
    return {"jobs": items[:50]}


@router.get("/jobs/{job_id}", dependencies=[Depends(require_auth)])
def get_generation_job(job_id: int, request: Request):
    owner = current_request_owner(request)
    with _JOBS_LOCK:
        rec = _JOBS.get(job_id)
    if rec is None or not (rec.get("owner") == owner or _sees_all_jobs(owner)):
        raise HTTPException(404, "Job not found.")
    return {k: v for k, v in rec.items() if k != "owner"}


@router.post("/jobs/{job_id}/cancel", dependencies=[Depends(require_auth)])
def cancel_generation_job(job_id: int, request: Request):
    from ruinedfooocus.app import async_worker as worker

    owner = current_request_owner(request)
    job_owner = _cancel_owner(job_id, owner)
    if not worker.interrupt_processing(job_id, owner=job_owner):
        raise HTTPException(404, "Job is not active or belongs to another session.")
    _mark_cancelled(job_id, job_owner)
    return {"cancelled": True, "job_id": job_id}


def _set_paused(job_id, request, paused):
    from ruinedfooocus.app import async_worker as worker

    owner = _cancel_owner(job_id, current_request_owner(request))
    if not worker.pause_processing(job_id, owner=owner, paused=paused):
        raise HTTPException(404, "Job is not active or belongs to another session.")
    with _JOBS_LOCK:
        if job_id in _JOBS and _JOBS[job_id]["status"] in ("queued", "running", "paused"):
            # A job paused in the queue goes back to waiting.
            waiting = _JOBS[job_id]["status_text"] == "Queued"
            _JOBS[job_id]["status"] = "paused" if paused else "queued" if waiting else "running"
    event = "job.paused" if paused else "job.resumed"
    ws_manager.broadcast_sync(event, {"job_id": job_id}, owner=owner)
    return {"paused": paused, "job_id": job_id}


@router.post("/jobs/{job_id}/pause", dependencies=[Depends(require_auth)])
def pause_generation_job(job_id: int, request: Request):
    """Hold a job at its next sampling step; its models stay loaded."""
    return _set_paused(job_id, request, True)


@router.post("/jobs/{job_id}/resume", dependencies=[Depends(require_auth)])
def resume_generation_job(job_id: int, request: Request):
    return _set_paused(job_id, request, False)


@router.post("/stop", dependencies=[Depends(require_auth)])
def stop_active_generation(request: Request):
    from ruinedfooocus.app import async_worker as worker

    owner = current_request_owner(request)
    stopped = []
    with _JOBS_LOCK:
        active_ids = [
            jid
            for jid, rec in _JOBS.items()
            if rec["status"] in ("queued", "running", "paused")
            and (rec.get("owner") == owner or _sees_all_jobs(owner))
        ]
    for jid in active_ids:
        # Each job as its own owner: one that cannot be stopped (already done,
        # pruned) no longer stops the rest with an error.
        job_owner = _cancel_owner(jid, owner)
        if worker.interrupt_processing(jid, owner=job_owner):
            stopped.append(jid)
            _mark_cancelled(jid, job_owner)
    return {"stopped": stopped}


def _size_list(payload):
    import ruinedfooocus.app.state as shared

    sizes = shared.resolution_settings
    return {
        "resolutions": sizes.choices_for_model(
            payload.family, payload.checkpoint, shared.performance_settings
        ),
        "saved_sizes": sizes.saved_sizes(),
    }


@router.post("/sizes", dependencies=[Depends(require_owner_mode)])
def save_size(payload: SavedSizeRequest):
    """Keep a custom size for a model family under a name."""
    import ruinedfooocus.app.state as shared

    try:
        selection = shared.resolution_settings.save_custom(
            payload.name, payload.width, payload.height, payload.family
        )
        return {"selection": selection, **_size_list(payload)}
    except (ValueError, OSError) as error:
        raise HTTPException(400, str(error)) from error


@router.post("/sizes/remove", dependencies=[Depends(require_owner_mode)])
def remove_size(payload: SavedSizeRequest):
    import ruinedfooocus.app.state as shared

    try:
        shared.resolution_settings.remove_custom(payload.selection)
        return _size_list(payload)
    except (ValueError, OSError) as error:
        raise HTTPException(400, str(error)) from error


@router.post("/replay", dependencies=[Depends(require_owner_mode)])
def replay_image_metadata(payload: ReplayRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.gallery.actions import pasted_setup, resolve_setup

    if payload.text:
        try:
            setup, missing = pasted_setup(payload.text, shared.models)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        if setup.get("steps") is not None:
            setup["custom_steps"] = setup["steps"]
        # The pasted prompt is complete: no styles are added to it.
        return {"setup": {**setup, "style_selection": []}, "missing_model": missing}
    target = Path(payload.path).expanduser().resolve()
    if not target.is_file():
        raise HTTPException(404, "Image file not found.")
    from ruinedfooocus.features.gallery.imagebrowser import get_media_metadata, get_png_metadata

    try:
        # resolve_setup reads the image's saved parameters, not its path.
        info = (
            get_png_metadata(str(target))
            if target.suffix.lower() == ".png"
            else get_media_metadata(target)
        )
        metadata, checkpoint, loras = resolve_setup(info.get("parameters", info), shared.models)
    except (ValueError, OSError) as error:
        raise HTTPException(400, str(error)) from error
    # The saved settings with the checkpoint and LoRAs resolved to installed files,
    # LoRAs in the saved "weight - name" form the page reads.
    setup = dict(metadata, base_model_name=checkpoint)
    setup["loras"] = [["", f"{weight} - {name}"] for name, weight in loras]
    if setup.get("steps") is not None:
        setup["custom_steps"] = setup["steps"]
    from ruinedfooocus.features.generation import comfy_templates

    template = setup.get("comfy_template")
    chosen = (setup.get("comfy_template_options") or {}).get(template) or {}
    if (
        template
        and setup.get("sampling_defaults_source")
        and comfy_templates.few_step_mode(template, chosen)
    ):
        # Turbo's own steps and CFG come with its switch. As the user's values they
        # stayed when Turbo was turned off: 30 steps at CFG 1.
        for key in ("steps", "custom_steps", "cfg"):
            setup.pop(key, None)
    # An upscaled or Hires image was generated smaller; Create needs that size.
    if setup.get("generation_width") and setup.get("generation_height"):
        setup["width"], setup["height"] = setup["generation_width"], setup["generation_height"]
    # A video: the length and frame rate that were asked for, and its start image while
    # that file still exists.
    for key in ("video_length", "video_frame_rate", "audio_duration"):
        if setup.get(f"requested_{key}") is not None:
            setup[key] = setup[f"requested_{key}"]
    for path_key, url_key in (
        ("media_image", "media_image_url"),
        ("media_end_image", "media_end_image_url"),
        ("media_video", "media_video_url"),
        ("media_audio", "media_audio_url"),
        ("media_voice", "media_voice_url"),
        ("media_model", "media_model_url"),
    ):
        source_val = setup.get(path_key)
        if isinstance(source_val, str) and source_val:
            from ruinedfooocus.integrations.media_paths import media_file_url
            from ruinedfooocus.server.routes.media import _resolve_allowed_file

            try:
                setup[url_key] = media_file_url(_resolve_allowed_file(source_val))
            except HTTPException:
                setup.pop(path_key, None)
    return {"setup": setup}


def _control_guides(model, family):
    """What ControlNet can take from a picture on this model: {guide: "own" | "file"}.

    "own" runs the model's own ComfyUI control workflow, which brings its ControlNet and
    its settings; "file" applies a ControlNet file. A guide left out cannot run.
    """
    from ruinedfooocus.features.generation import comfy_templates

    fits = _control_family(family)
    guides = {}
    for kind in ("canny", "depth", "sketch"):
        try:
            own = bool(model) and comfy_templates.control_template_for(model, kind) is not None
        except Exception:  # Without ComfyUI's data only the file route is known.
            own = False
        if own:
            guides[kind] = "own"
        elif fits and (kind != "sketch" or fits == "SDXL"):
            guides[kind] = "file"
    if fits == "SDXL":
        guides["recolour"] = "file"
    if fits and guides.get("canny") != "own":
        guides["control"] = "file"
    if fits == "QwenImage":
        guides["alimama"] = "file"
    return guides


def _control_family(family):
    try:
        from ruinedfooocus.features.image_editing.control_candidates import model_family

        return model_family(family)
    except Exception:
        return None
