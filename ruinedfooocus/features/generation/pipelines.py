from ruinedfooocus.app.state import state
import ruinedfooocus.app.state as shared

import ruinedfooocus.features.image_editing.controlnet as controlnet


class NoPipeLine:
    pipeline_type = []


def selected_pipeline():
    from ruinedfooocus.app.resource_lifecycle import remember_pipeline

    selected = state["pipeline"]
    remember_pipeline(selected)
    return selected


def _switch_engine(current, chosen):
    """Release the other engine's loaded models when Create changes engine."""
    was_template = "comfy_template" in getattr(current, "pipeline_type", ())
    is_template = "comfy_template" in getattr(chosen, "pipeline_type", ())
    if current is not None and was_template != is_template:
        from ruinedfooocus.backends.comfy import workflow_runner

        workflow_runner.release()
    return chosen


def _select_image_pipeline(gen_data):
    from ruinedfooocus.features.generation import comfy_templates

    values = getattr(getattr(shared, "settings", None), "default_settings", {})
    current = state["pipeline"]
    try:
        from ruinedfooocus.backends.comfy import vram_budget

        vram_budget.apply()
    except Exception:  # ComfyUI not initialised (CPU-only or tests): nothing to budget.
        pass
    template = comfy_templates.select(gen_data, values)
    if (getattr(current, "template_id", None), getattr(current, "components", None)) == (
        template.template_id,
        template.components,
    ):
        return current
    return _switch_engine(current, template)


# What ComfyUI last ran for a job: see ``_runtime_key``.
_LAST_RUNTIME = {"key": None}


def _runtime_key(selected):
    """Which ComfyUI workload a pipeline is, for freeing models between media.

    Image templates share one key: ComfyUI swaps image models itself, and two jobs of
    one model keep it loaded. A video, audio or 3D template is keyed by template (its
    models are large and seldom shared: 3D shape -> texturing differ), and mesh tools
    and audio.cpp by runtime. None: not ComfyUI (chat, automation) or a utility."""
    kinds = getattr(selected, "pipeline_type", ())
    if "mesh_tools" in kinds:
        return "mesh_tools"
    if "audiocpp" in kinds:
        return "audiocpp"
    if "comfy_template" in kinds:
        from ruinedfooocus.features.generation.comfy_templates import safe_template_kind

        template_id = getattr(selected, "template_id", None)
        kind = safe_template_kind(template_id) if template_id else "image"
        return "template:image" if kind == "image" else f"template:{kind}:{template_id}"
    return None


def release_on_runtime_change(selected):
    """Free ComfyUI's loaded models when this job's workload differs from the last
    one's (image -> 3D -> mesh tools -> texturing...): mesh nodes and the next model
    then get the whole GPU instead of spilling or failing out of memory. Two jobs of
    the same workload keep their models (batches stay fast). True when released."""
    key = _runtime_key(selected)
    if key is None:
        return False
    previous, _LAST_RUNTIME["key"] = _LAST_RUNTIME["key"], key
    if previous is None or previous == key:
        return False
    import sys

    if sys.modules.get("comfy.model_management") is None:
        return False  # ComfyUI never loaded a model in this process.
    from ruinedfooocus.backends.comfy import workflow_runner

    workflow_runner.release()
    return True


def update(gen_data):
    selected = _update(gen_data)
    release_on_runtime_change(selected)
    return selected


def _update(gen_data):
    from ruinedfooocus.features.image_processing.utility_kinds import (
        NATIVE_VISION_KINDS,
        normalized,
    )

    from ruinedfooocus.features.image_processing import image_composition
    from ruinedfooocus.features.image_processing import still_image_utilities as depth_utilities
    from ruinedfooocus.features.models.image_scope import (
        require_image_family,
        require_image_operation,
    )

    if gen_data.get("task_type") != "llama":
        require_image_operation(gen_data)

    prompt = gen_data.get("prompt", "")
    if (
        "_api_job" in gen_data
        or gen_data.get("task_type") == "tool_call"
        or gen_data.get("_metadata_prompt")
    ):
        # External prompts and imported metadata are data, not local commands.
        prompt = ""
    cn_settings = controlnet.get_settings(gen_data)
    cn_type = cn_settings.get("type", "")
    composition_utility = image_composition.handles(cn_type)
    native_utility = normalized(cn_type) in NATIVE_VISION_KINDS
    depth_utility = depth_utilities.is_utility(cn_type)
    if depth_utility and "native_vision" in getattr(state.get("pipeline"), "pipeline_type", ()):
        from ruinedfooocus.features.image_processing.native_vision import clear_model
        from ruinedfooocus.features.image_processing.native_seedvr2 import (
            clear_model as clear_seedvr2,
        )

        clear_model(state["pipeline"])
        clear_seedvr2(state["pipeline"])
    if not depth_utility and "depth_utility" in getattr(state.get("pipeline"), "pipeline_type", ()):
        depth_utilities.clear_model(state["pipeline"])
    native_utility = native_utility or depth_utility
    if native_utility or composition_utility:
        prompt = ""  # Utilities never interpret prompt commands.
    if not native_utility and "native_vision" in getattr(
        state.get("pipeline"), "pipeline_type", ()
    ):
        from ruinedfooocus.features.image_processing.native_vision import clear_model

        clear_model(state["pipeline"])
        from ruinedfooocus.features.image_processing.native_seedvr2 import (
            clear_model as clear_seedvr2,
        )

        clear_seedvr2(state["pipeline"])
    if cn_type.lower() in ("upscale", "rembg"):
        prompt = ""  # An explicit utility cannot be redirected by a free prompt command.
    if (
        gen_data.get("task_type") != "llama"
        and gen_data.get("inpaint_toggle")
        and (native_utility or composition_utility or cn_type.lower() in ("upscale", "rembg"))
    ):
        raise ValueError("Turn off inpainting before running a standalone image tool.")

    from ruinedfooocus.features.generation import audiocpp_pipeline

    if not gen_data.get(audiocpp_pipeline.MODEL_KEY) and gen_data.get("task_type") != "llama":
        # audio.cpp keeps its model in VRAM; other GPU work gets it back. Not a chat
        # turn: a voice conversation loaded its models again for every sentence. Loading
        # a chat model frees them itself.
        from ruinedfooocus.backends.audiocpp import server as audiocpp_server

        audiocpp_server.stop()
    try:
        if gen_data.get(audiocpp_pipeline.MODEL_KEY):
            if state["pipeline"] is None or "audiocpp" not in state["pipeline"].pipeline_type:
                state["pipeline"] = audiocpp_pipeline.pipeline()
            return selected_pipeline()
        from ruinedfooocus.features.generation import mesh_tools_pipeline

        if gen_data.get(mesh_tools_pipeline.KEY):
            # A mesh tool runs ComfyUI's mesh nodes (or Sculta), not an image model.
            if state["pipeline"] is None or "mesh_tools" not in state["pipeline"].pipeline_type:
                state["pipeline"] = mesh_tools_pipeline.pipeline()
            return selected_pipeline()
        if gen_data.get("task_type") != "llama" and cn_type.lower() == "faceswap":
            raise ValueError(
                "Face swapping is not available. Use Restore cropped face for restoration."
            )
        if "task_type" in gen_data and gen_data["task_type"] == "llama":
            if state["pipeline"] is None or "llama" not in state["pipeline"].pipeline_type:
                from ruinedfooocus.features.chat import llama_pipeline

                state["pipeline"] = llama_pipeline.pipeline()

        elif prompt.lower() == "ruinedfooocuslogo":
            if state["pipeline"] is None or "template" not in state["pipeline"].pipeline_type:
                from ruinedfooocus.features.automation import template_pipeline

                state["pipeline"] = template_pipeline.pipeline()

        elif prompt.startswith("#!"):
            if state["pipeline"] is None or "hashbang" not in state["pipeline"].pipeline_type:
                from ruinedfooocus.features.automation import hashbang_pipeline

                state["pipeline"] = hashbang_pipeline.pipeline()

        elif prompt.lower().startswith("search:"):
            if state["pipeline"] is None or "search" not in state["pipeline"].pipeline_type:
                from ruinedfooocus.features.automation import search_pipeline

                state["pipeline"] = search_pipeline.pipeline()

        elif cn_type.lower() == "upscale":
            if state["pipeline"] is None or "upscale" not in state["pipeline"].pipeline_type:
                from ruinedfooocus.features.image_processing import upscale_pipeline

                state["pipeline"] = upscale_pipeline.pipeline()

        elif cn_type.lower() == "rembg":
            if state["pipeline"] is None or "rembg" not in state["pipeline"].pipeline_type:
                from ruinedfooocus.features.image_processing import rembg_pipeline

                state["pipeline"] = rembg_pipeline.pipeline()

        elif composition_utility:
            from ruinedfooocus.features.image_processing import image_composition_pipeline

            if (
                state["pipeline"] is None
                or "image_composition" not in state["pipeline"].pipeline_type
            ):
                state["pipeline"] = image_composition_pipeline.pipeline()

        elif native_utility:
            if depth_utility:
                from ruinedfooocus.features.image_processing import depth_utility_pipeline

                if (
                    state["pipeline"] is None
                    or "depth_utility" not in state["pipeline"].pipeline_type
                ):
                    state["pipeline"] = depth_utility_pipeline.pipeline()
            elif (
                state["pipeline"] is None or "native_vision" not in state["pipeline"].pipeline_type
            ):
                from ruinedfooocus.features.image_processing import native_vision_pipeline

                state["pipeline"] = native_vision_pipeline.pipeline()

        else:
            baseModel = None
            if "base_model_name" in gen_data:
                file = shared.models.get_file("checkpoints", gen_data["base_model_name"])
                if file is None:
                    file = ""
                    baseModel = "None"
                else:
                    path = shared.models.get_models_by_path("checkpoints", file)
                    baseModel = shared.models.get_model_base(path)
            require_image_family(baseModel)
            if state["pipeline"] is None:
                state["pipeline"] = NoPipeLine()
            if baseModel is not None:
                state["pipeline"] = _select_image_pipeline(gen_data)

        if state["pipeline"] is None or len(state["pipeline"].pipeline_type) == 0:
            print("Using default pipeline.")
            state["pipeline"] = _select_image_pipeline(gen_data)

        return selected_pipeline()
    except Exception as error:
        # Let the worker report the failure and restore controls for retry.
        raise RuntimeError(f"Could not select generation pipeline: {error}") from error
