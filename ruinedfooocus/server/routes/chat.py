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
from ruinedfooocus.server.schemas import (
    AssistantSaveRequest,
    ChatCompletionRequest,
    ChatLoadRequest,
)

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

_ACTIVE_CHAT_LOCK = threading.Lock()
_ACTIVE_CHAT_JOBS: dict[tuple, object] = {}


@router.get("/models", dependencies=[Depends(require_owner_mode)])
def get_chat_models():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.backends.llama.moe_cache import public_moe_cache_state
    from ruinedfooocus.features.chat.llama_models import local_models
    from ruinedfooocus.features.chat.llama_vision import vision_models
    from ruinedfooocus.features.chat.sampling_sources import source_evidence

    models_map = local_models()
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

    moe = {}
    try:
        moe = public_moe_cache_state(shared.settings.default_settings)
    except Exception:
        pass

    active_pipeline = shared.state.get("pipeline")
    is_llama = active_pipeline is not None and "llama" in getattr(
        active_pipeline, "pipeline_type", ()
    )
    active_model = getattr(active_pipeline, "model_path", None) if is_llama else None
    vision_projector = getattr(active_pipeline, "vision_projector", None) if is_llama else None

    return {
        "models": items,
        "projectors": projectors,
        "selected": shared.settings.default_settings.get("llm_model", ""),
        "active_model": str(active_model) if active_model else None,
        "vision_projector": str(vision_projector) if vision_projector else None,
        "moe_cache": moe,
    }


@router.get("/assistants", dependencies=[Depends(require_owner_mode)])
def list_assistants():
    from ruinedfooocus.features.chat.assistants import assistant_choices, assistant_info, assistant_revision
    from ruinedfooocus.integrations.media_paths import media_file_url

    items = []
    for label, identity in assistant_choices():
        info = assistant_info(identity)
        avatar = info.get("avatar")
        try:
            rev = assistant_revision(identity) if identity == "__normal__" or str(identity).startswith("user:") else None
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
    from ruinedfooocus.features.chat.assistants import assistant_revision, save_assistant as _save_assistant

    avatar = None
    if payload.avatar_data:
        raw = payload.avatar_data.split(",", 1)[1] if "," in payload.avatar_data else payload.avatar_data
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
    from ruinedfooocus.features.chat.assistants import assistant_revision, delete_assistant as _delete_assistant

    try:
        rev = assistant_revision(identity) if identity.startswith("user:") else None
        _delete_assistant(identity, revision=rev)
    except (ValueError, OSError) as error:
        raise HTTPException(400, str(error)) from error
    return {"deleted": identity}


@router.post("/load", dependencies=[Depends(require_owner_mode)])
def load_chat_model(payload: ChatLoadRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app import async_worker as worker

    shared.settings.default_settings["llm_model"] = payload.model
    shared.settings.save_settings()
    task_id = worker.add_task(
        {
            "task_type": "llama",
            "load_only": True,
            "llm_model": payload.model,
            "vision_projector": payload.projector,
        }
    )
    return {"task_id": task_id, "model": payload.model, "status": "loading"}


@router.post("/unload", dependencies=[Depends(require_owner_mode)])
def unload_chat_model():
    from ruinedfooocus.app import async_worker as worker

    task_id = worker.add_task({"task_type": "llama", "unload": True})
    return {"task_id": task_id, "status": "unloading"}


@router.post("/completions", dependencies=[Depends(require_owner_mode)])
async def chat_completions(payload: ChatCompletionRequest, request: Request):
    import ruinedfooocus.app.api_runtime as api_runtime
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat.assistants import assistant_info

    owner = current_request_owner(request)
    if payload.model:
        selected = api_runtime.resolve_model(
            payload.model if "/" in payload.model else f"chat/{payload.model}", "chat"
        )
        model_id = payload.model if "/" in payload.model else f"chat/{payload.model}"
    else:
        model_id, selected = api_runtime.configured_chat_model()

    messages = list(payload.messages)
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
                p = Path(img_path).expanduser().resolve()
                if p.is_file():
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
            last_user["content"] = parts

    req_body = {
        "model": model_id,
        "messages": messages,
        "stream": payload.stream,
        "max_tokens": payload.max_tokens or shared.settings.default_settings.get("llm_n_predict", 1024),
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
        req_body["rf_attachments"] = payload.attachments

    job = api_runtime.chat(req_body, selected)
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
