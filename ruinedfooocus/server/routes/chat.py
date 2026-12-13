"""Local GGUF chat, assistants, model load/unload, and SSE streaming completions."""

import asyncio
import base64
import json
from pathlib import Path
import queue
import threading

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from ruinedfooocus.server.auth import current_request_owner, require_owner_mode
from ruinedfooocus.server.routes.media import _resolve_allowed_file
from ruinedfooocus.server.schemas import (
    AssistantSaveRequest,
    ChatCompletionRequest,
    ChatLoadRequest,
)
from ruinedfooocus.server.ws import ws_manager

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

_ACTIVE_CHAT_LOCK = threading.Lock()
_ACTIVE_CHAT_JOBS: dict[tuple, object] = {}
_CHAT_TASKS_LOCK = threading.Lock()
_CHAT_TASKS: dict[int, tuple[str, object]] = {}
_CHAT_LISTENER_INSTALLED = False


def _ensure_chat_ws_listener():
    global _CHAT_LISTENER_INSTALLED
    if _CHAT_LISTENER_INSTALLED:
        return
    from ruinedfooocus.app import async_worker as worker

    def on_worker_event(task_id, flag, product, owner):
        with _CHAT_TASKS_LOCK:
            entry = _CHAT_TASKS.get(task_id)
        if entry is None:
            return
        kind, task_owner = entry
        if flag == "download" and isinstance(product, (list, tuple)) and len(product) >= 3:
            ws_manager.broadcast_sync(
                "chat.download_progress",
                {
                    "task_id": task_id,
                    "received_bytes": product[0],
                    "total_bytes": product[1],
                    "bytes_per_sec": product[2],
                },
                owner=task_owner,
            )
        elif flag == "results":
            with _CHAT_TASKS_LOCK:
                _CHAT_TASKS.pop(task_id, None)
            if isinstance(product, dict) and product.get("error"):
                ws_manager.broadcast_sync(
                    "chat.model_error",
                    {"task_id": task_id, "error": str(product["error"])},
                    owner=task_owner,
                )
            elif kind == "unload":
                ws_manager.broadcast_sync(
                    "chat.model_unloaded", {"task_id": task_id}, owner=task_owner
                )
            else:
                ws_manager.broadcast_sync(
                    "chat.model_loaded",
                    {
                        "task_id": task_id,
                        "result": product if isinstance(product, dict) else {},
                    },
                    owner=task_owner,
                )

    worker.register_event_listener(on_worker_event)
    _CHAT_LISTENER_INSTALLED = True


@router.get("/models", dependencies=[Depends(require_owner_mode)])
def get_chat_models():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.resource_lifecycle import service_pipeline
    from ruinedfooocus.backends.llama.moe_cache import public_moe_cache_state
    from ruinedfooocus.features.chat.llama_models import (
        local_models,
        model_catalogue,
        model_label,
    )
    from ruinedfooocus.features.chat.llama_vision import vision_models
    from ruinedfooocus.features.chat.model_preparation import initialized_runtime_status
    from ruinedfooocus.features.chat.sampling_sources import source_evidence

    models_map = local_models()
    local_paths = {str(Path(p).resolve()) for p in models_map.values()}
    projectors = list(vision_models(shared.path_manager))
    items = []
    for name, path in models_map.items():
        p = Path(path)
        items.append(
            {
                "name": name,
                "path": str(p),
                "evidence": source_evidence(p) if p.is_file() else [],
            }
        )

    catalogue_groups = []
    try:
        raw_cat = model_catalogue()
        for group_name, choices in raw_cat.items():
            variants = []
            for label, value in choices:
                is_inst = (
                    value in models_map
                    or (
                        Path(str(value)).is_absolute()
                        and str(Path(str(value)).resolve()) in local_paths
                    )
                    or any(Path(lp).name == str(value) for lp in local_paths)
                )
                variants.append({"label": label, "value": value, "installed": is_inst})
            catalogue_groups.append(
                {
                    "name": group_name,
                    "label": model_label(group_name),
                    "variants": variants,
                }
            )
    except Exception:
        catalogue_groups = []

    moe = {}
    try:
        moe = public_moe_cache_state(shared.settings.default_settings)
    except Exception:
        pass

    runtime = initialized_runtime_status()
    owner_pipe = service_pipeline("chat")
    vision_projector = (
        getattr(owner_pipe, "vision_projector", None)
        if owner_pipe is not None and getattr(owner_pipe, "llm", None) is not None
        else None
    )

    runtime_info = {}
    try:
        from ruinedfooocus.backends.llama.llama_runtime_info import runtime_metadata

        runtime_info = runtime_metadata()
    except Exception:
        runtime_info = {}

    return {
        "models": items,
        "catalogue": catalogue_groups,
        "projectors": projectors,
        "selected": shared.settings.default_settings.get("llama_localfile", ""),
        "selected_projector": shared.settings.default_settings.get("llama_mmproj", "Auto"),
        "active_model": runtime.get("active_model"),
        "runtime_snapshot": runtime.get("runtime_snapshot"),
        "load_state": runtime.get("load_state"),
        "vision_projector": str(vision_projector) if vision_projector else None,
        "moe_cache": moe,
        "runtime_info": runtime_info,
        "xllamacpp_backend": shared.settings.default_settings.get("xllamacpp_backend", "Auto"),
    }


@router.get("/assistants", dependencies=[Depends(require_owner_mode)])
def list_assistants():
    from ruinedfooocus.features.chat.assistants import (
        assistant_choices,
        assistant_info,
        assistant_revision,
    )
    from ruinedfooocus.integrations.media_paths import media_file_url

    items = []
    for label, identity in assistant_choices():
        info = assistant_info(identity)
        avatar = info.get("avatar")
        try:
            rev = (
                assistant_revision(identity)
                if identity == "__normal__" or str(identity).startswith("user:")
                else None
            )
        except OSError:
            rev = None
        items.append(
            {
                "identity": identity,
                "label": label,
                "name": info.get("name", label),
                "system": info.get("system", ""),
                "revision": rev,
                "editable": identity == "__normal__" or str(identity).startswith("user:"),
                "avatar_url": media_file_url(avatar) if avatar and Path(avatar).is_file() else None,
            }
        )
    return {"assistants": items}


@router.post("/assistants", dependencies=[Depends(require_owner_mode)])
def save_assistant(payload: AssistantSaveRequest):
    from PIL import Image
    import io
    from ruinedfooocus.features.chat.assistants import (
        assistant_revision,
        save_assistant as _save_assistant,
    )

    avatar = None
    if payload.avatar_data:
        raw = (
            payload.avatar_data.split(",", 1)[1]
            if "," in payload.avatar_data
            else payload.avatar_data
        )
        with Image.open(io.BytesIO(base64.b64decode(raw, validate=True))) as img:
            img.load()
            avatar = img.copy()

    revision = None
    if payload.identity:
        try:
            revision = assistant_revision(payload.identity)
        except OSError:
            revision = None

    kwargs = {"identity": payload.identity, "revision": revision}
    if avatar is not None:
        kwargs["avatar"] = avatar
    saved_id, saved_rev = _save_assistant(payload.name, payload.system, **kwargs)
    return {"identity": saved_id, "revision": saved_rev}


@router.delete("/assistants/{identity}", dependencies=[Depends(require_owner_mode)])
def delete_assistant(identity: str):
    from ruinedfooocus.features.chat.assistants import (
        assistant_revision,
        delete_assistant as _delete_assistant,
    )

    try:
        rev = assistant_revision(identity) if identity.startswith("user:") else None
        _delete_assistant(identity, revision=rev)
    except (ValueError, OSError) as error:
        raise HTTPException(400, str(error)) from error
    return {"deleted": identity}


@router.post("/load", dependencies=[Depends(require_owner_mode)])
def load_chat_model(payload: ChatLoadRequest, request: Request):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app import async_worker as worker

    _ensure_chat_ws_listener()
    owner = current_request_owner(request)
    shared.settings.default_settings["llama_localfile"] = payload.model
    shared.settings.default_settings["llama_mmproj"] = payload.projector or "Auto"
    shared.settings.save_settings()
    vision_enabled = bool(payload.projector and payload.projector not in ("", "None"))
    try:
        task_id = worker.add_task(
            {
                "task_type": "llama",
                "load_only": True,
                "model": payload.model,
                "vision_enabled": vision_enabled,
            }
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(400, str(error)) from error
    with _CHAT_TASKS_LOCK:
        _CHAT_TASKS[task_id] = ("load", owner)
    return {"task_id": task_id, "model": payload.model, "status": "loading"}


@router.post("/unload", dependencies=[Depends(require_owner_mode)])
def unload_chat_model(request: Request):
    from ruinedfooocus.app import async_worker as worker

    _ensure_chat_ws_listener()
    owner = current_request_owner(request)
    task_id = worker.add_task({"task_type": "llama", "unload": True})
    with _CHAT_TASKS_LOCK:
        _CHAT_TASKS[task_id] = ("unload", owner)
    return {"task_id": task_id, "status": "unloading"}


def _start_chat(payload, owner, request):
    """Resolve the model, read attached files and submit the chat (blocking work)."""
    import ruinedfooocus.app.api_runtime as api_runtime
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat.assistants import assistant_info

    try:
        if payload.model:
            model_id = payload.model if "/" in payload.model else f"chat/{payload.model}"
            model_id, selected = api_runtime.resolve_model(model_id, "chat")
        else:
            model_id, selected = api_runtime.configured_chat_model()
    except ValueError as error:
        raise HTTPException(400, str(error)) from error

    messages = [dict(m) for m in payload.messages]
    if payload.assistant:
        info = assistant_info(payload.assistant)
        sys_prompt = info.get("system", "").strip()
        if sys_prompt and not any(m.get("role") == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": sys_prompt})

    if payload.images:
        last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        if last_user is not None:
            text_part = last_user.get("content", "")
            parts = (
                list(text_part)
                if isinstance(text_part, list)
                else [{"type": "text", "text": str(text_part)}]
            )
            for img_path in payload.images:
                # Only app media (outputs, uploads, model previews) can be attached.
                p = _resolve_allowed_file(str(img_path))
                if p.is_file():
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    parts.append(
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
                    )
            last_user["content"] = parts

    if payload.image_tool_mode in ("preview", "run") and payload.stream and not payload.attachments:
        return _image_chat_stream(payload, messages, selected, request, owner)

    req_body = {
        "model": model_id,
        "messages": messages,
        "stream": payload.stream,
        "max_tokens": payload.max_tokens
        or shared.settings.default_settings.get("llm_n_predict", 1024),
        "image_tool_intent": payload.image_tool_mode,
    }
    if payload.temperature is not None:
        req_body["temperature"] = payload.temperature
    if payload.top_p is not None:
        req_body["top_p"] = payload.top_p
    if payload.top_k is not None:
        req_body["top_k"] = payload.top_k
    if payload.repeat_penalty is not None:
        req_body["repeat_penalty"] = payload.repeat_penalty
    if payload.min_p is not None:
        req_body["min_p"] = payload.min_p
    if payload.reasoning_effort is not None:
        req_body["reasoning_effort"] = payload.reasoning_effort
    if payload.attachments:
        inline_attachments = []
        names = list(payload.attachment_names or [])
        for index, att in enumerate(payload.attachments):
            if isinstance(att, dict):
                inline_attachments.append(att)
                continue
            p = _resolve_allowed_file(str(att))
            raw_bytes = p.read_bytes()
            # The uploaded file's own name (only its last part), else the stored name.
            given = Path(str(names[index])).name.strip() if index < len(names) else ""
            name = given if given and Path(given).suffix.lower() == p.suffix.lower() else p.name
            if len(raw_bytes) > 256 * 1024:
                raise HTTPException(400, f"Attachment '{name}' exceeds 256 KiB limit.")
            inline_attachments.append(
                {"name": name, "data": base64.b64encode(raw_bytes).decode("ascii")}
            )
        req_body["rf_attachments"] = inline_attachments

    try:
        return api_runtime.chat(req_body, selected)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@router.post("/completions", dependencies=[Depends(require_owner_mode)])
async def chat_completions(payload: ChatCompletionRequest, request: Request):
    import ruinedfooocus.app.api_runtime as api_runtime

    owner = current_request_owner(request)
    # Model lookup, file reads and job setup block; keep them off the event loop.
    started = await asyncio.to_thread(_start_chat, payload, owner, request)
    if isinstance(started, StreamingResponse):
        return started
    job = started
    with _ACTIVE_CHAT_LOCK:
        _ACTIVE_CHAT_JOBS[owner] = job

    if not payload.stream:
        try:
            result = await asyncio.to_thread(api_runtime.wait_for_result, job, 600)
            return result
        finally:
            with _ACTIVE_CHAT_LOCK:
                _ACTIVE_CHAT_JOBS.pop(owner, None)

    async def event_stream():
        try:
            while True:
                if await request.is_disconnected():
                    job.cancelled.set()
                    return
                try:
                    kind, value = await asyncio.to_thread(job.events.get, True, 0.25)
                except queue.Empty:
                    continue
                if kind == "chunk":
                    yield f"data: {json.dumps(value)}\n\n"
                elif kind == "result":
                    yield f"data: {json.dumps({'done': True, 'result': value})}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                else:
                    yield f"data: {json.dumps({'error': str(value)})}\n\n"
                    return
        finally:
            job.cancelled.set()
            with _ACTIVE_CHAT_LOCK:
                _ACTIVE_CHAT_JOBS.pop(owner, None)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/stop", dependencies=[Depends(require_owner_mode)])
def stop_chat(request: Request):
    owner = current_request_owner(request)
    with _ACTIVE_CHAT_LOCK:
        job = _ACTIVE_CHAT_JOBS.pop(owner, None)
    if job is not None:
        job.cancelled.set()
        return {"stopped": True}
    return {"stopped": False}


def _create_image_settings(shared):
    """A Create job's settings for the default model at its recommended size."""
    from ruinedfooocus.server.routes.generation import job_settings
    from ruinedfooocus.server.routes.system import _default_checkpoint
    from ruinedfooocus.server.schemas import GenerationJobRequest

    defaults = dict(shared.settings.default_settings)
    checkpoint = defaults.get("base_model_name") or _default_checkpoint(shared, defaults)
    metadata = (
        shared.models.get_models_by_path("checkpoints", checkpoint, fetch=False)
        if checkpoint
        else None
    )
    family = shared.models.get_model_base(metadata) if metadata else "Unknown"
    _, recommended, _ = shared.resolution_settings.model_selection(
        family, None, True, checkpoint, shared.performance_settings
    )
    width, height = shared.resolution_settings.aspect_ratios.get(recommended) or (1024, 1024)
    return job_settings(
        GenerationJobRequest(
            prompt="",
            checkpoint=checkpoint,
            width=width,
            height=height,
            aspect_ratio=recommended,
        )
    )


def _image_chat_stream(payload, messages, selected, request, owner):
    """Chat that may run one image action: the worker's chat loop with image tools.

    Image settings are the saved Create defaults; the reply streams in the same
    chunk format as plain chat, with any generated image as a Markdown image.
    """
    import ruinedfooocus.app.async_worker as worker
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.resource_lifecycle import _REQUEST_OWNER
    from ruinedfooocus.features.chat.image_tool_requests import ChatPermissionSession

    system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
    history = [m for m in messages if m.get("role") in ("user", "assistant")]
    gen_data = {
        "task_type": "llama",
        "model": str(selected["path"] if isinstance(selected, dict) else selected),
        "system": system,
        "history": history,
        "image_tool_intent": payload.image_tool_mode,
        "force_image": payload.image_tool_mode == "run",
        "image_settings": _create_image_settings(shared),
    }
    if payload.max_tokens:
        gen_data["max_tokens"] = payload.max_tokens
    token = _REQUEST_OWNER.set(owner)
    try:
        # This turn may run one image action with the Create defaults.
        gen_data["_chat_tool_permissions"] = ChatPermissionSession().capture(
            owner, enable_image_generation=True
        )
        task_id = worker.add_task(gen_data)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    finally:
        _REQUEST_OWNER.reset(token)

    def next_result():
        while True:
            result = worker.registry.result(task_id)
            if result is not None:
                return result

    def reply(history_or_text):
        if isinstance(history_or_text, list) and history_or_text:
            last = history_or_text[-1]
            return str(last.get("content", "")) if last.get("role") == "assistant" else ""
        return history_or_text if isinstance(history_or_text, str) else ""

    async def event_stream():
        sent = ""
        while True:
            if await request.is_disconnected():
                worker.interrupt_processing(task_id)
                return
            try:
                flag, product = await asyncio.to_thread(next_result)
            except RuntimeError as error:
                yield f"data: {json.dumps({'error': str(error)})}\n\n"
                return
            if flag == "preview":
                text = reply(product)
                if text.startswith(sent) and len(text) > len(sent):
                    delta, sent = text[len(sent) :], text
                    yield f"data: {json.dumps({'choices': [{'delta': {'content': delta}}]})}\n\n"
            elif flag == "results":
                if isinstance(product, dict) and product.get("error"):
                    yield f"data: {json.dumps({'error': str(product['error'])})}\n\n"
                    return
                final = {"choices": [{"message": {"content": reply(product) or sent}}]}
                yield f"data: {json.dumps({'done': True, 'result': final})}\n\n"
                yield "data: [DONE]\n\n"
                return

    return StreamingResponse(event_stream(), media_type="text/event-stream")
