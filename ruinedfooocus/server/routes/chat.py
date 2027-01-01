"""Local GGUF chat, assistants, model load/unload, and SSE streaming completions."""

import asyncio
import base64
from concurrent.futures import CancelledError
import json
import re
from pathlib import Path
import queue
import threading

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ruinedfooocus.server.auth import current_request_owner, require_owner_mode
from ruinedfooocus.server.routes.media import _resolve_allowed_file, read_body
from ruinedfooocus.server.schemas import (
    AssistantSaveRequest,
    StartupAssistantRequest,
    ChatCompletionRequest,
    ChatLoadRequest,
)
from ruinedfooocus.server.ws import ws_manager

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

_ACTIVE_CHAT_LOCK = threading.Lock()
_ACTIVE_CHAT_JOBS: dict[tuple, object] = {}
_CHAT_TASKS_LOCK = threading.RLock()
# Final events of a load/unload task that ended before its entry existed.
_CHAT_EARLY: dict[int, list] = {}
_CHAT_ON_EVENT = None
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
            if entry is None and flag in ("results", "cancelled"):
                _CHAT_EARLY.setdefault(task_id, []).append((flag, product, owner))
                while len(_CHAT_EARLY) > 64:
                    _CHAT_EARLY.pop(next(iter(_CHAT_EARLY)))
        if entry is None:
            return
        kind, task_owner = entry
        if flag == "cancelled":
            # Ended by the queue before it ran: the UI's loading state ends too.
            flag, product = "results", product or {"error": "The operation was stopped."}
        # Download progress shows in Downloads (managed_job_download), not here.
        if flag == "results":
            with _CHAT_TASKS_LOCK:
                _CHAT_TASKS.pop(task_id, None)
            if kind == "measure":
                from ruinedfooocus.backends.llama import drafter_bench

                failed = product.get("error") if isinstance(product, dict) else None
                drafter_bench.ended(str(failed) if failed else None)
            if isinstance(product, dict) and product.get("error"):
                ws_manager.broadcast_sync(
                    "chat.model_error",
                    {"task_id": task_id, "error": str(product["error"])},
                    owner=task_owner,
                )
            elif kind in ("unload", "measure"):  # A measurement leaves no model loaded.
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

    global _CHAT_ON_EVENT
    _CHAT_ON_EVENT = on_worker_event
    worker.register_event_listener(on_worker_event)
    _CHAT_LISTENER_INSTALLED = True


def _add_chat_task(worker, data, kind, owner):
    """Queue a load/unload task with its entry in place before any of its events
    (a task can end at once, on this thread or another)."""
    with _CHAT_TASKS_LOCK:
        task_id = worker.add_task(data)
        _CHAT_TASKS[task_id] = (kind, owner)
        early = _CHAT_EARLY.pop(task_id, ())
    for flag, product, event_owner in early:
        if _CHAT_ON_EVENT is not None:
            _CHAT_ON_EVENT(task_id, flag, product, event_owner)
    return task_id


def _drafters(path, settings):
    """(drafter Auto uses, every drafter for the model) for Chat's Drafter picker."""
    from ruinedfooocus.features.chat.draft_models import (
        built_in_mtp,
        drafter_choice,
        drafter_for,
        drafters_for,
        split_choice,
    )

    try:
        names = [found.name for found, _ in drafters_for(path)]
        choice = split_choice(drafter_choice(settings, path))[0]
        if built_in_mtp(path) and choice in ("Auto", "Built-in"):
            return "built-in (MTP)", ["Built-in", *names]
        found = drafter_for(path, choice=choice if choice != "Built-in" else None)
    except Exception:
        return None, []
    return (found[0].name if found else None), names


@router.get("/models", dependencies=[Depends(require_owner_mode)])
def get_chat_models():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.resource_lifecycle import service_pipeline
    from ruinedfooocus.backends.llama.moe_cache import (
        moe_cache_cpu_share_capability,
        public_moe_cache_state,
    )
    from ruinedfooocus.features.chat.llama_models import (
        local_models,
        model_catalogue,
        model_label,
    )
    from ruinedfooocus.features.chat.llama_vision import projector_setting, vision_projectors
    from ruinedfooocus.features.chat.model_preparation import initialized_runtime_status
    from ruinedfooocus.features.chat.sampling_sources import source_evidence

    models_map = local_models()
    local_paths = {str(Path(p).resolve()) for p in models_map.values()}
    # The projector files, not the chat models that use them (the menu saved a chat
    # model as the projector).
    projectors = list(vision_projectors(shared.path_manager))
    from ruinedfooocus.features.chat import llama_vision

    def reads_pictures(model) -> bool | None:
        """True when the model reads pictures itself (its catalogue entry names a
        projector), False when the catalogue knows it as text-only, None for a file
        the catalogue does not know (the user may pair it with a projector)."""
        entry = llama_vision.vision_entry(shared.path_manager, model)
        return bool(entry.get("mmproj")) if entry else None

    from ruinedfooocus.features.chat.model_discovery import is_vision_model

    vision_roots = [
        Path(root).resolve() for root in shared.path_manager.get_model_folders("vision")
    ]

    def category(name, path=None):
        """vision: a model made to read pictures (kept apart from chat models)."""
        resolved = Path(str(path)).resolve() if path and Path(str(path)).is_absolute() else None
        in_vision = resolved is not None and any(resolved.is_relative_to(r) for r in vision_roots)
        return "vision" if in_vision or is_vision_model(name) else "chat"

    items = []
    for name, path in models_map.items():
        p = Path(path)
        items.append(
            {
                "name": name,
                "path": str(p),
                "category": category(name, p),
                "evidence": source_evidence(p) if p.is_file() else [],
                "vision": reads_pictures(p),
                # For a model dropped in by hand: the installed projector named for it
                # (picked under Projector), and the drafter that runs beside it.
                "suggested_projector": llama_vision.local_projector(shared.path_manager, name, p),
                "drafter": (drafters := _drafters(p, shared.settings.default_settings))[0],
                "drafters": drafters[1],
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
                variants.append(
                    {
                        "label": label,
                        "value": value,
                        "installed": is_inst,
                        "vision": reads_pictures(value),
                        "category": category(value, value),
                    }
                )
            # An installed file listed by its path ("Local") is not listed again by its
            # catalogue name, which read "Download" though it is on disk.
            local_names = {
                Path(str(v["value"])).name for v in variants if Path(str(v["value"])).is_absolute()
            }
            variants = [
                v
                for v in variants
                if Path(str(v["value"])).is_absolute() or str(v["value"]) not in local_names
            ]
            catalogue_groups.append(
                {
                    "name": group_name,
                    "label": model_label(group_name),
                    "variants": variants,
                }
            )
    except Exception:
        catalogue_groups = []

    runtime = initialized_runtime_status()
    moe = (runtime.get("runtime_snapshot") or {}).get("moe_cache")
    if not moe:  # No model is loaded: what the settings ask for.
        try:
            moe = public_moe_cache_state(
                moe_cache_cpu_share_capability(shared.settings.default_settings)
            )
        except ValueError:  # Extra arguments that make no sense: the load says which.
            moe = {}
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

    selected_name = shared.settings.default_settings.get("llama_localfile", "")
    return {
        "models": items,
        "catalogue": catalogue_groups,
        "projectors": projectors,
        "selected": selected_name,
        "selected_projector": projector_setting(shared.settings.default_settings),
        "drafter_choices": dict(shared.settings.default_settings.get("llm_drafter_choice") or {}),
        "active_model": runtime.get("active_model"),
        "image_tools_too_small": bool(runtime.get("image_tools_too_small")),
        "runtime_snapshot": runtime.get("runtime_snapshot"),
        "load_state": runtime.get("load_state"),
        "vision_projector": str(vision_projector) if vision_projector else None,
        "vision_reviewers": _available_vision_reviewers(models_map, shared.path_manager),
        "moe_cache": moe,
        "runtime_info": runtime_info,
        "llama_backend": shared.settings.default_settings.get("llama_backend", "Auto"),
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
    import ruinedfooocus.app.state as shared

    startup = shared.settings.default_settings.get("llama_assistant") or "__normal__"
    known = {item["identity"] for item in items}
    return {"assistants": items, "startup": startup if startup in known else "__normal__"}


@router.put("/assistants/startup", dependencies=[Depends(require_owner_mode)])
def save_startup_assistant(payload: StartupAssistantRequest):
    """The assistant a new chat starts with after RF starts."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat.assistants import assistant_choices

    if payload.identity not in {identity for _, identity in assistant_choices()}:
        raise HTTPException(404, "This assistant is no longer available.")
    shared.settings.default_settings["llama_assistant"] = payload.identity
    shared.settings.save_settings()
    return {"startup": payload.identity}


def _document_files(paths, names):
    """Attached files as Chat's attachments: their own name and their content."""
    from ruinedfooocus.features.chat.attachments import MAX_FILE_BYTES
    from ruinedfooocus.features.chat.document_extraction import (
        DOCUMENT_SUFFIXES,
        MAX_DOCUMENT_BYTES,
    )

    files = []
    for index, value in enumerate(paths):
        path = _resolve_allowed_file(str(value))
        content = path.read_bytes()
        # The uploaded file's own name (only its last part), else the stored name.
        given = Path(str(names[index])).name.strip() if index < len(names) else ""
        name = given if given and Path(given).suffix.lower() == path.suffix.lower() else path.name
        suffix = path.suffix.lower()
        limit = MAX_DOCUMENT_BYTES if suffix in DOCUMENT_SUFFIXES else MAX_FILE_BYTES
        if len(content) > limit:
            size = f"{limit // 1024**2} MB" if limit >= 1024**2 else f"{limit // 1024} KB"
            raise HTTPException(400, f"'{name}' is too large: at most {size}.")
        files.append({"name": name, "data": base64.b64encode(content).decode("ascii")})
    return files


class UnlockRequest(BaseModel):
    path: str
    password: str | None = Field(default=None, max_length=200, repr=False)


@router.post("/documents/unlock", dependencies=[Depends(require_owner_mode)])
def unlock_document(payload: UnlockRequest):
    """Whether an attached PDF asks for a password; with the right one, the path of a copy
    without it, kept for a day."""
    import uuid

    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat.document_extraction import unlocked_pdf
    from ruinedfooocus.integrations.media_paths import unlocked_folder

    path = _resolve_allowed_file(payload.path)
    if path.suffix.lower() != ".pdf":
        return {"locked": False, "path": payload.path}
    try:
        copy = unlocked_pdf(path.read_bytes(), payload.password)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    if copy is None:
        return {"locked": True}
    if not copy:
        return {"locked": False, "path": payload.path}
    target = unlocked_folder(shared.path_manager) / f"{uuid.uuid4().hex}.pdf"
    target.write_bytes(copy)
    return {"locked": False, "path": str(target)}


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
        try:
            with Image.open(io.BytesIO(base64.b64decode(raw, validate=True))) as img:
                img.load()
                avatar = img.copy()
        except (ValueError, OSError, Image.DecompressionBombError) as error:
            raise HTTPException(400, "This picture can't be read. Choose another one.") from error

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
    from ruinedfooocus.features.chat import memories

    try:
        rev = assistant_revision(identity) if identity.startswith("user:") else None
        _delete_assistant(identity, revision=rev)
        memories.forget_assistant(identity)
    except (ValueError, OSError) as error:
        raise HTTPException(400, str(error)) from error
    return {"deleted": identity}


@router.post("/load", dependencies=[Depends(require_owner_mode)])
def load_chat_model(payload: ChatLoadRequest, request: Request):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app import async_worker as worker

    _ensure_chat_ws_listener()
    owner = current_request_owner(request)
    vision_enabled = bool(payload.projector and payload.projector not in ("", "None"))
    if vision_enabled and not payload.own_reader:
        from ruinedfooocus.features.chat.llama_vision import reader_file

        settings = {**shared.settings.default_settings, "llama_mmproj": payload.projector}
        vision_enabled = reader_file(shared.path_manager, settings, payload.model) is not None
    # Before the task, which reads them: with the previous picture reader the first message
    # loaded the model a second time.
    defaults = shared.settings.default_settings
    chosen = {"llama_localfile": payload.model, "llama_mmproj": payload.projector or "Auto"}
    before = {key: defaults.get(key) for key in chosen}
    defaults.update(chosen)
    try:
        task_id = _add_chat_task(
            worker,
            {
                "task_type": "llama",
                "load_only": True,
                "model": payload.model,
                "vision_enabled": vision_enabled,
            },
            "load",
            owner,
        )
    except Exception as error:
        # Only a model that is there becomes the one Chat starts with.
        defaults.update(before)
        if isinstance(error, (ValueError, RuntimeError)):
            raise HTTPException(400, str(error)) from error
        raise
    shared.settings.save_settings()
    return {"task_id": task_id, "model": payload.model, "status": "loading"}


class DrafterBenchRequest(BaseModel):
    model: str


@router.post("/drafter-benchmark", dependencies=[Depends(require_owner_mode)])
def start_drafter_benchmark(payload: DrafterBenchRequest, request: Request):
    """Find fastest: measure no drafter and each drafter of a model on this PC (it
    unloads Chat while it runs, a minute or two per option); the winner is saved."""
    from ruinedfooocus.app import async_worker as worker
    from ruinedfooocus.backends.llama import drafter_bench
    from ruinedfooocus.features.chat.llama_models import local_models

    path = next((value for name, value in local_models().items() if name == payload.model), None)
    if path is None:
        raise HTTPException(404, f"{payload.model} is not installed.")
    with drafter_bench._LOCK:
        if drafter_bench.STATE["running"]:
            raise HTTPException(409, "A measurement is already running.")
        drafter_bench.STATE.update(
            running=True, model=payload.model, done=0, total=0, result=None, error=None
        )
    _ensure_chat_ws_listener()
    try:
        task_id = _add_chat_task(
            worker,
            # Without its name the default chat model would be prepared, and downloaded.
            {"task_type": "llama", "drafter_bench": str(path), "model": str(path)},
            "measure",
            current_request_owner(request),
        )
    except Exception as error:
        drafter_bench.ended(str(error))
        if isinstance(error, (ValueError, RuntimeError)):
            raise HTTPException(400, str(error)) from error
        raise
    return {"task_id": task_id, "status": "measuring"}


@router.get("/drafter-benchmark", dependencies=[Depends(require_owner_mode)])
def drafter_benchmark_status():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.backends.llama import drafter_bench

    return {
        **drafter_bench.STATE,
        "saved": shared.settings.default_settings.get("llm_drafter_bench") or {},
    }


@router.post("/unload", dependencies=[Depends(require_owner_mode)])
def unload_chat_model(request: Request):
    from ruinedfooocus.app import async_worker as worker

    _ensure_chat_ws_listener()
    owner = current_request_owner(request)
    try:
        task_id = _add_chat_task(worker, {"task_type": "llama", "unload": True}, "unload", owner)
    except (ValueError, RuntimeError) as error:
        raise HTTPException(400, str(error)) from error
    return {"task_id": task_id, "status": "unloading"}


_CAPTION_REVIEWERS = (
    ("florence", "Florence-2"),
    ("florence-large", "Florence-2 Large"),
    ("brainblip", "BrainBLIP"),
    ("anime", "Anime tagger (PixAI)"),
    ("clip", "CLIP"),
)
_CAPTION_KEYS = {key for key, _ in _CAPTION_REVIEWERS}


def _available_vision_reviewers(models_map: dict, path_manager) -> list[dict]:
    from ruinedfooocus.features.chat import llama_vision

    reviewers = [
        {
            "value": "auto",
            "label": "Auto",
            "kind": "auto",
        }
    ]
    for name, path in sorted(models_map.items(), key=lambda item: item[0].casefold()):
        if llama_vision.model_has_vision(path):
            reviewers.append(
                {
                    "value": name,
                    "label": f"{name} (Vision LLM)",
                    "kind": "vlm",
                    "path": str(path),
                }
            )
    # Each captioner downloads its model on first use: whether it is here, and its size.
    try:
        from ruinedfooocus.core.cache_contract import configured_cache_root
        from ruinedfooocus.features.image_processing.caption_downloads import caption_downloads
        import ruinedfooocus.app.state as shared

        costs = caption_downloads(
            configured_cache_root(path_manager) / "popular",
            Path(path_manager.model_paths["cache_path"]) / "clip-interrogator",
            fetch=not shared.models.offline,
        )
    except Exception:
        costs = {}
    for key, label in _CAPTION_REVIEWERS:
        reviewers.append({"value": key, "label": label, "kind": "captioner", **costs.get(key, {})})
    return reviewers


def _local_vlm_with_projector(models_map: dict, path_manager) -> str | None:
    """An installed Vision GGUF whose matching mmproj is also on disk: the quickest to
    load that still sees well. SmolVLM 256M called a photo of a fox a painting, so
    models under half a billion weights come last."""
    from ruinedfooocus.features.chat import llama_vision
    from ruinedfooocus.features.chat.model_profiles import model_parameters

    def rank(item):
        weights = model_parameters(item[1]) or float("inf")
        return weights < 500_000_000, weights, item[0].casefold()

    for _name, path in sorted(models_map.items(), key=rank):
        entry = llama_vision.vision_entry(path_manager, path)
        mmproj = entry.get("mmproj")
        if not mmproj:
            continue
        mm_path = Path(str(mmproj)).expanduser()
        if not mm_path.is_file():
            mm_path = path_manager.get_folder_file_path("vision", str(mmproj))
        if mm_path is not None and Path(mm_path).is_file():
            return str(path)
    return None


def _resolve_vision_strategy(
    selected_path: str,
    settings_values: dict,
    reviewer_choice: str | None,
    models_map: dict,
    path_manager,
    own_reader: bool = True,
) -> tuple[str, str | None]:
    from ruinedfooocus.features.chat import llama_vision

    if llama_vision.requested_vision(selected_path, settings_values, True) and (
        own_reader or llama_vision.reader_file(path_manager, settings_values, selected_path)
    ):
        return ("native", None)

    choice = (reviewer_choice or "auto").strip()
    if choice in _CAPTION_KEYS:
        return ("captioner", choice)
    if choice and choice != "auto":
        if choice in models_map:
            return ("vlm", str(models_map[choice]))
        for path in models_map.values():
            if str(path) == choice or Path(str(path)).name == Path(choice).name:
                return ("vlm", str(path))
        if Path(choice).is_file():
            return ("vlm", choice)
        raise HTTPException(400, f"Selected vision reviewer '{choice}' is not installed.")

    installed_vlm = _local_vlm_with_projector(models_map, path_manager)
    if installed_vlm:
        return ("vlm", installed_vlm)
    return ("captioner", "florence")


def _inspect_reviewer(payload, model) -> str | None:
    """The vision model that looks at a picture for a chat model that cannot: the one
    chosen in Chat, else an installed one. None when the model sees itself
    or no vision model is installed."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat.llama_models import local_models

    try:
        strategy, target = _resolve_vision_strategy(
            str(model),
            shared.settings.default_settings,
            payload.vision_reviewer,
            local_models(),
            shared.path_manager,
            payload.own_reader,
        )
    except HTTPException:
        return None
    return target if strategy == "vlm" and target else None


def _caption_image_fallback(image_path: Path, engine: str) -> str:
    from PIL import Image, ImageOps
    from ruinedfooocus.features.image_processing import interrogate, transparency

    kind = engine if engine in _CAPTION_KEYS else "florence"
    with Image.open(image_path) as img:
        prepared = transparency.flatten(ImageOps.exif_transpose(img))
        try:
            text = interrogate.queued_caption(prepared, kind, style="descriptive")
        except CancelledError:  # The user stopped the model's download.
            text = ""
    return (text or "").strip()


_APP_MEMORY_LINES = re.compile(
    r"^\*(?:Remembered|Already remembered|Forgot|Memory updated|Memory unchanged|"
    r"Nothing like that is remembered|No such memory note|Several notes match|Kept)[^\n]*\*[ \t]*$\n?",
    re.M,
)


def _loaded_context():
    """The resident chat model's context size, else the configured one."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.resource_lifecycle import service_pipeline
    from ruinedfooocus.features.chat import context_usage

    owner = service_pipeline("chat")
    size = context_usage.context_size(owner.llm) if owner is not None and owner.llm else None
    return size or int(shared.settings.default_settings.get("llm_n_ctx") or 0) or None


def _chat_ended(owner, job):
    """Forget a finished turn for Stop, unless a newer one has taken its place."""
    with _ACTIVE_CHAT_LOCK:
        if _ACTIVE_CHAT_JOBS.get(owner) is job:
            _ACTIVE_CHAT_JOBS.pop(owner)


def _with_memory_and_summary(messages, payload):
    """Messages with one system prompt holding the assistant's instructions, the
    memories (memory on) and the summary of compacted messages; and those parts as
    text, for the context meter."""
    from ruinedfooocus.features.chat import context_usage, memories

    summary = ""
    kept = []
    for message in messages:
        if message.get("summary"):
            summary = str(message.get("content") or "")  # The newest summary wins.
        else:
            message = {k: v for k, v in message.items() if k != "summary"}
            if message.get("role") == "assistant" and isinstance(message.get("content"), str):
                # The app's memory lines are for the user: a model that read them
                # copied them into its next reply, over and over.
                # A reply of such lines only still takes its turn.
                said = _APP_MEMORY_LINES.sub("", message["content"]).rstrip()
                message["content"] = said or ("OK." if message["content"].strip() else "")
            kept.append(message)
    base = next((m.get("content", "") for m in kept if m.get("role") == "system"), "")
    # Always-loaded notes and titles of the rest, within a share of the loaded
    # context; the rule for the memory tool comes with the tool.
    remembered = (
        memories.prompt_block(payload.assistant, context=_loaded_context())
        if payload.memory
        else ""
    )
    system = context_usage.system_prompt(base, remembered, summary)
    kept = [m for m in kept if m.get("role") != "system"]
    if system:
        kept.insert(0, {"role": "system", "content": system})
    parts = {"system": base, "memories": remembered, "summary": summary}
    return kept, parts


def _switched_off(payload):
    """What the model has to know about the media switches at the message box that are off: asked
    for a picture it wrote computer code, and nothing told the user why."""
    if payload.compact or payload.media_tools is None:  # None: not the page, no switches.
        return ""
    from ruinedfooocus.core.translation_manager import localize, request_locale

    locale = request_locale()

    names = {"image": "Image", "video": "Video", "3d": "3D", "audio": "Audio"}
    on = set(payload.media_tools or ())
    if payload.image_tool_mode != "text" or payload.update_create_prompt:
        on.add("image")
    named = {kind: f'"{localize(name, locale)}"' for kind, name in names.items()}
    off = [name for kind, name in named.items() if kind not in on]
    if not off:
        return ""
    # Told only what is off, models refused the kinds that are on too.
    can = (
        f"The user has turned on {', '.join(named[kind] for kind in names if kind in on)}: when "
        "asked for that, call its tool right away, and never say that it has to be turned on. "
        if on
        else ""
    )
    return (
        f'{can}These switches are off now, under "Can make" in the message box: {", ".join(off)}. '
        "You can't make those yourself. If the user asks you to draw or make something of a kind that is off, don't "
        "write code or a drawing in characters: say in one sentence, in the user's language, which switch to turn on."
    )


# What the page's sampling sliders start at (frontend/src/components/chat/sampling.ts). It
# sends them all with every message, so only a moved one says what the user wants.
PAGE_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "repeat_penalty": 1.1,
    "min_p": 0.05,
}


def _chosen_sampling(payload):
    """The sampling values the user changed; the others stay the model's own."""
    values = {name: getattr(payload, name) for name in PAGE_SAMPLING}
    return {
        name: value
        for name, value in values.items()
        if value is not None and value != PAGE_SAMPLING[name]
    }


def _start_chat(payload, owner, request):
    """Resolve the model, read attached files and submit the chat (blocking work)."""
    import ruinedfooocus.app.api_runtime as api_runtime
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat import llama_vision
    from ruinedfooocus.features.chat.assistants import assistant_info
    from ruinedfooocus.features.chat.llama_models import local_models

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
    messages, context_parts = _with_memory_and_summary(messages, payload)
    if note := _switched_off(payload):
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] += f"\n\n{note}"
        else:
            messages.insert(0, {"role": "system", "content": note})
        context_parts["system"] = f"{context_parts.get('system') or ''}\n\n{note}".strip()

    image_paths = []
    for img_path in payload.images or ():
        if not img_path:
            continue
        p = _resolve_allowed_file(str(img_path))
        if p.is_file():
            image_paths.append(p)

    strategy, reviewer_target = ("native", None)
    if image_paths and not payload.vision:
        strategy = "off"  # Pictures stay attached for tools, unread by the model.
    elif image_paths:
        selected_path = str(selected["path"] if isinstance(selected, dict) else selected)
        strategy, reviewer_target = _resolve_vision_strategy(
            selected_path,
            shared.settings.default_settings,
            payload.vision_reviewer,
            local_models(),
            shared.path_manager,
            payload.own_reader,
        )

    use_image_worker = (
        payload.stream
        and not payload.attachments
        and (
            payload.image_tool_mode in ("preview", "run")
            # Video, 3D or audio switched on alone still needs the tool path.
            or bool(payload.media_tools)
            or bool(payload.update_create_prompt)
            or (bool(image_paths) and strategy == "vlm")
            # Compaction runs on the Chat worker, which loads the model as for a turn;
            # with memory on, the worker offers the memory tool.
            or payload.compact
            or payload.memory
        )
    )

    if image_paths and "chat-reviews" in image_paths[0].parts:
        from ruinedfooocus.features.chat.media_review import note

        about = note(image_paths[0])
        last = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        if about and last is not None and isinstance(last.get("content"), str):
            last["content"] += f"\n(About the attached picture, not part of the request: {about})"
    if image_paths:
        if strategy == "captioner":
            observations = []
            for p in image_paths:
                obs = _caption_image_fallback(p, reviewer_target or "florence")
                if obs:
                    observations.append(f"[{p.name}] {obs}" if len(image_paths) > 1 else obs)
            if not observations:
                raise HTTPException(
                    500, f"Vision fallback ({reviewer_target}) returned no image description."
                )
            llama_vision.attach_reviewer_observation(messages, "\n\n".join(observations))
        elif strategy == "native" and not use_image_worker:
            last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
            if last_user is not None:
                text_part = last_user.get("content", "")
                parts = (
                    list(text_part)
                    if isinstance(text_part, list)
                    else [{"type": "text", "text": str(text_part)}]
                )
                detail = (
                    payload.image_detail
                    if payload.image_detail in ("standard", "high")
                    else "standard"
                )
                for p in image_paths:
                    parts.append(llama_vision.image_content(p, detail=detail))
                last_user["content"] = parts

    if use_image_worker:
        return _image_chat_stream(
            payload,
            messages,
            selected,
            request,
            owner,
            image_paths=image_paths,
            vision_strategy=strategy,
            vision_reviewer=reviewer_target,
            context_parts=context_parts,
        )

    req_body = {
        "model": model_id,
        "messages": messages,
        "stream": payload.stream,
        "max_tokens": payload.max_tokens
        or shared.settings.default_settings.get("llm_n_predict", 1024),
        "image_tool_intent": payload.image_tool_mode,
    }
    req_body.update(_chosen_sampling(payload))
    if payload.reasoning_effort is not None:
        req_body["reasoning_effort"] = payload.reasoning_effort
    if payload.attachments:
        req_body["rf_attachments"] = _document_files(payload.attachments, payload.attachment_names)
    if payload.vision and (payload.attachments or strategy == "vlm"):
        # A chat model without eyes: another one describes the pictures and reads scans.
        model = selected["path"] if isinstance(selected, dict) else selected
        reader = reviewer_target if strategy == "vlm" else _inspect_reviewer(payload, model)
        if reader:
            pictures = image_paths if strategy == "vlm" else []
            req_body["rf_reader"] = {"model": reader, "pictures": pictures}
    req_body["rf_own_reader"] = payload.own_reader

    try:
        req_body["rf_context_parts"] = context_parts
        return api_runtime.chat(req_body, selected)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except RuntimeError as error:  # The queue is full.
        raise HTTPException(429, str(error)) from error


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
            _chat_ended(owner, job)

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
                elif job.cancelled.is_set():
                    # Stop is what the person asked for, not an error.
                    yield "data: [DONE]\n\n"
                    return
                else:
                    yield f"data: {json.dumps({'error': str(value)})}\n\n"
                    return
        finally:
            job.cancelled.set()
            _chat_ended(owner, job)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get("/memories", dependencies=[Depends(require_owner_mode)])
def list_memories(assistant: str | None = None):
    """An assistant's memory notes, and the folder they are kept in."""
    from ruinedfooocus.features.chat import memories

    return {
        "memories": memories.load(assistant),
        "folder": str(memories.folder(assistant)),
        "categories": list(memories.CATEGORIES),
        "always": list(memories.ALWAYS),
    }


@router.post("/memories", dependencies=[Depends(require_owner_mode)])
def add_memory(payload: dict = Body(...)):
    from ruinedfooocus.features.chat import memories

    row = memories.add(
        payload.get("text"),
        "user",
        payload.get("assistant"),
        payload.get("details") or "",
        payload.get("category") or "user",
    )
    if row is None:
        raise HTTPException(400, "Write a memory that is not saved yet.")
    return row


class MemoryFile(BaseModel):
    name: str = Field(max_length=300)
    text: str


class MemoryImportRequest(BaseModel):
    files: list[MemoryFile] = Field(min_length=1, max_length=300)
    assistant: str | None = None


@router.post("/memories/import", dependencies=[Depends(require_owner_mode)])
def import_memories(payload: MemoryImportRequest):
    """Keep markdown or text files as notes: the memory files of another program, a CLAUDE.md."""
    from ruinedfooocus.features.chat import memories

    saved, refused = memories.import_files(
        [(file.name, file.text) for file in payload.files], payload.assistant
    )
    return {"saved": saved, "refused": refused}


@router.put("/memories/{memory_id}", dependencies=[Depends(require_owner_mode)])
def edit_memory(memory_id: str, payload: dict = Body(...)):
    from ruinedfooocus.features.chat import memories

    if not memories.update(
        memory_id,
        payload.get("text"),
        payload.get("assistant"),
        payload.get("details"),
        payload.get("category"),
    ):
        raise HTTPException(404, "No such memory.")
    return {"updated": True}


@router.delete("/memories/{memory_id}", dependencies=[Depends(require_owner_mode)])
def delete_memory(memory_id: str, assistant: str | None = None):
    from ruinedfooocus.features.chat import memories

    if not memories.delete(memory_id, assistant):
        raise HTTPException(404, "No such memory.")
    return {"deleted": True}


@router.delete("/memories", dependencies=[Depends(require_owner_mode)])
def clear_memories(assistant: str | None = None):
    from ruinedfooocus.features.chat import memories

    memories.clear(assistant)
    return {"cleared": True}


class _WorkerTurn:
    """A turn on the Chat worker, for Stop: setting ``cancelled`` ends its task."""

    def __init__(self, interrupt):
        self.cancelled = self
        self._stopped = threading.Event()
        self._interrupt = interrupt

    def set(self):
        self._stopped.set()
        self._interrupt()

    def is_set(self):
        return self._stopped.is_set()


def _live_update(sent, text):
    """The stream event that turns the shown ``sent`` into ``text``, and what is then shown.

    Thinking is still being written while no answer follows it, so its closing tag is held
    back: the text then only grows. A turn that starts over (after a tool call) replaces it.
    """
    if text.startswith("<think>") and text.rstrip().endswith("</think>"):
        text = text.rstrip().removesuffix("</think>")
    if text == sent or not text:
        return None, sent
    if text.startswith(sent):
        return {"choices": [{"delta": {"content": text[len(sent) :]}}]}, text
    return {"replace": text}, text


@router.post("/stop", dependencies=[Depends(require_owner_mode)])
def stop_chat(request: Request):
    owner = current_request_owner(request)
    with _ACTIVE_CHAT_LOCK:
        job = _ACTIVE_CHAT_JOBS.pop(owner, None)
    if job is not None:
        job.cancelled.set()
        return {"stopped": True}
    return {"stopped": False}


def _create_image_settings(shared, checkpoint=None):
    """A Create job's settings for the default model (or ``checkpoint``) at its
    recommended size, with that model's own recipe (steps, CFG, sampler)."""
    from ruinedfooocus.server.routes.generation import job_settings
    from ruinedfooocus.server.routes.system import _default_checkpoint
    from ruinedfooocus.server.schemas import GenerationJobRequest

    defaults = dict(shared.settings.default_settings)
    checkpoint = checkpoint or _default_checkpoint(shared, defaults)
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


def _conversation_image(history, image_paths, manager):
    """The picture Chat's image tools work on: one attached to this message, else the
    latest image Chat showed in this conversation (only from RF's outputs)."""
    from urllib.parse import parse_qs, urlparse

    from ruinedfooocus.features.chat.llama_vision import _generated_images

    if image_paths:
        return Path(image_paths[0])
    outputs = Path(manager.model_paths["temp_outputs_path"]).resolve()
    for message in reversed(history):
        content = message.get("content")
        if message.get("role") != "assistant" or not isinstance(content, str):
            continue
        for url in reversed(re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", content)):
            path = _generated_images.get(url)
            if path is None:
                found = parse_qs(urlparse(url).query).get("path")
                path = Path(found[0]).resolve() if found else None
            if path is not None and path.is_relative_to(outputs) and path.is_file():
                return path
    return None


def _media_picture(media_tools, history, image_paths, manager):
    """The picture a video or 3D model starts from, or None. With only the Video switch on
    it was not looked up: "a video of this dragon" showed another animal."""
    if not {"video", "3d"} & set(media_tools or ()):
        return None
    shown = _conversation_image(history, image_paths, manager)
    return str(shown) if shown is not None else None


def _editor_context(path, owner):
    """An Editor session on ``path``, so Chat may edit, upscale or inspect it."""
    from ruinedfooocus.features.gallery.editor_session import default_store
    from ruinedfooocus.features.gallery.image_metadata import read_metadata

    snapshot = default_store().start(
        str(path), provenance=read_metadata(str(path)) or {}, owner=owner
    )
    return {
        "session_id": snapshot.session_id,
        "revision": snapshot.revision,
        "source_id": snapshot.current.artifact_id,
    }


def _image_chat_stream(
    payload,
    messages,
    selected,
    request,
    owner,
    *,
    image_paths: list[Path] | None = None,
    vision_strategy: str = "native",
    vision_reviewer: str | None = None,
    context_parts: dict | None = None,
):
    """Chat that may run an image action or external vision review: the worker's
    chat loop with image tools and reviewer preparation.

    Image settings are the saved Create defaults; the reply streams in the same
    chunk format as plain chat, with any generated image as a Markdown image.
    """
    import ruinedfooocus.app.async_worker as worker
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.resource_lifecycle import _REQUEST_OWNER
    from ruinedfooocus.features.chat.image_tool_requests import ChatPermissionSession
    from ruinedfooocus.features.chat.context_usage import THINKING_MARK

    system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
    history = [m for m in messages if m.get("role") in ("user", "assistant")]
    # Chat may start jobs when images (Run or Draft only) or any other media are on;
    # the image tools themselves follow image_tool_mode.
    enable_generation = not payload.compact and (
        payload.image_tool_mode in ("preview", "run") or bool(payload.media_tools)
    )
    detail = payload.image_detail if payload.image_detail in ("standard", "high") else "standard"
    gen_data = {
        "task_type": "llama",
        "model": str(selected["path"] if isinstance(selected, dict) else selected),
        "system": system,
        "history": history,
        # Context meter and compaction: the system prompt's parts, memory on, and
        # whether this request summarizes instead of answering.
        "context_parts": context_parts or {},
        "memory_enabled": bool(payload.memory),
        # Each assistant keeps its own memory notes.
        "memory_scope": payload.assistant,
        "compact": bool(payload.compact),
        "image_tool_intent": "text" if payload.compact else payload.image_tool_mode,
        "force_image": bool(payload.force_image),
        "image_detail": detail,
        "enable_image_generation": enable_generation,
        "update_create_prompt": bool(payload.update_create_prompt) and not payload.compact,
        "image_settings": _create_image_settings(shared),
        # Media tools (video, 3D, audio) start jobs: the media chosen in Chat, or all
        # of them with image actions on Run.
        "media_tools": (
            []
            if payload.compact
            else list(payload.media_tools)
            if payload.media_tools is not None
            else (["video", "3d", "audio"] if payload.image_tool_mode == "run" else [])
        ),
        "chat_image_paths": [str(p) for p in image_paths or ()],
        "review_results": bool(payload.review_results),
        "sampling": _chosen_sampling(payload),
        "_chat_owner": owner,
    }
    if image_paths:
        from ruinedfooocus.server.routes.generation import _load_pil

        gen_data["image_source"] = "Uploaded image"
        gen_data["image_reference"] = _load_pil(str(image_paths[0]))
        if vision_strategy == "native":
            gen_data["vision_enabled"] = True
        elif vision_strategy == "vlm" and vision_reviewer:
            gen_data["vision_enabled"] = True
            gen_data["vision_model"] = vision_reviewer
    reviewing = bool(image_paths) and "chat-reviews" in Path(image_paths[0]).parts
    if payload.image_tool_mode in ("preview", "run") and not reviewing:
        # Edit, upscale, remove background and inspect act on a selected Editor
        # image: the attached picture or the latest one Chat made here. Without it
        # Chat could only make new images (an "edit" of an attached picture became a
        # text-to-image run). A review picture of a video or 3D result (media-preview)
        # is only looked at: the model answers, or remakes the result with its tool.
        source = _conversation_image(history, image_paths, shared.path_manager)
        if source is not None:
            try:
                gen_data["editor_context"] = _editor_context(source, owner)
                gen_data["_tool_source_path"] = str(source)
            except (OSError, ValueError) as error:
                print(f"[Chat] The image cannot be edited here: {error}")
            reviewer = _inspect_reviewer(payload, gen_data["model"])
            if reviewer:
                # A chat model that cannot see asks this one what the picture shows
                # (LFM3 otherwise described a picture it never saw).
                gen_data["inspect_reviewer"] = reviewer
    if not reviewing and (
        shown := _media_picture(payload.media_tools, history, image_paths, shared.path_manager)
    ):
        gen_data["_chat_picture"] = shown
    if payload.max_tokens:
        gen_data["max_tokens"] = payload.max_tokens
    if payload.reasoning_effort:
        # Low/Medium/High: mapped onto the loaded model's own thinking control.
        gen_data["reasoning_level"] = payload.reasoning_effort
    elif reviewing or payload.force_image:
        # Turns the app starts (checking a video or 3D result it made, an explicit
        # image action) need a verdict or one tool call, not a long think: Qwen 3.8
        # and Muse default to their highest effort.
        gen_data["reasoning_level"] = "low"
    token = _REQUEST_OWNER.set(owner)
    try:
        # Capture explicit permissions from this browser request.
        gen_data["_chat_tool_permissions"] = ChatPermissionSession().capture(
            owner,
            enable_image_generation=enable_generation,
            update_create_prompt=bool(payload.update_create_prompt),
        )
        task_id = worker.add_task(gen_data)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except RuntimeError as error:  # The queue is full.
        raise HTTPException(429, str(error)) from error
    finally:
        _REQUEST_OWNER.reset(token)

    def next_result():
        # Short waits, so a closed tab is noticed between events even while an
        # image tool call runs for minutes.
        return worker.registry.result(task_id, timeout=0.5)

    def reply(history_or_text):
        if isinstance(history_or_text, list) and history_or_text:
            last = history_or_text[-1]
            return str(last.get("content", "")) if last.get("role") == "assistant" else ""
        return history_or_text if isinstance(history_or_text, str) else ""

    turn = _WorkerTurn(lambda: worker.interrupt_processing(task_id))
    with _ACTIVE_CHAT_LOCK:
        _ACTIVE_CHAT_JOBS[owner] = turn

    async def event_stream():
        ended = False
        try:
            async for chunk in _turn_events():
                yield chunk
            ended = True
        finally:
            _chat_ended(owner, turn)
            # Closed by the client or the server (a disconnect, a cancelled
            # response): the turn and its image tool calls stop too.
            if not ended:
                worker.interrupt_processing(task_id)

    def finished(text):
        final = {"choices": [{"message": {"content": text}}]}
        yield f"data: {json.dumps({'done': True, 'result': final})}\n\n"
        yield "data: [DONE]\n\n"

    async def _turn_events():
        sent = ""
        while True:
            if await request.is_disconnected():
                worker.interrupt_processing(task_id)
                return
            try:
                event = await asyncio.to_thread(next_result)
                failure = None
            except RuntimeError as error:
                event, failure = None, error
            if turn.cancelled.is_set():
                # Stop keeps what was written so far, as on a turn without tools.
                written = "" if sent == THINKING_MARK else sent
                if written.startswith("<think>") and "</think>" not in written:
                    written += "</think>"
                for line in finished(written):
                    yield line
                return
            if failure is not None:
                yield f"data: {json.dumps({'error': str(failure)})}\n\n"
                return
            if event is None:
                continue
            flag, product = event
            if flag == "preview":
                update, sent = _live_update(sent, reply(product))
                if update:
                    yield f"data: {json.dumps(update)}\n\n"
            elif flag == "chat_prompt_proposal":
                # The tool's result wraps the proposal ({status, prompt_proposal:
                # {prompt, turn_id}}); the page reads prompt_proposal.prompt.
                proposal = (
                    product.get("prompt_proposal", product) if isinstance(product, dict) else None
                )
                yield f"data: {json.dumps({'prompt_proposal': proposal})}\n\n"
            elif flag == "image_tool_result":
                yield f"data: {json.dumps({'image_tool_result': product})}\n\n"
            elif flag == "context_usage":
                yield f"data: {json.dumps({'context': product})}\n\n"
            elif flag == "results":
                if isinstance(product, dict) and product.get("error"):
                    yield f"data: {json.dumps({'error': str(product['error'])})}\n\n"
                    return
                for line in finished(reply(product) or sent):
                    yield line
                return

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# --- Discover: LM Studio-style chat model search ---------------------------------


@router.get("/discover", dependencies=[Depends(require_owner_mode)])
def discover_chat_models(feed: str = "curated", q: str = "", kind: str = "chat"):
    """Chat or vision GGUF repositories: curated (lmstudio-community), newest, trending
    or search, each with its capabilities (tools, vision, reasoning)."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.chat import model_discovery

    if shared.models.offline:
        raise HTTPException(409, "Offline mode: finding models needs a connection.")
    try:
        items = model_discovery.search(
            feed, configured_cache_root(shared.path_manager) / "popular", q, kind=kind
        )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except Exception as error:
        raise HTTPException(502, "Hugging Face did not answer. Try again later.") from error
    return {"feed": feed, "kind": kind, "items": items}


def _memory():
    """GPU VRAM and system RAM in bytes (None when unknown)."""
    from ruinedfooocus.server.routes.models import _gpu_vram_bytes

    try:
        import psutil

        ram = int(psutil.virtual_memory().total)
    except Exception:
        ram = None
    return _gpu_vram_bytes(), ram


def _repository_files(repo):
    """A repository's files; 404 for one that is not there, 502 without an answer."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.chat import model_discovery

    try:
        return model_discovery.repository_files(
            repo, configured_cache_root(shared.path_manager) / "popular"
        )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except Exception as error:
        # A repository that does not exist answers like a private one.
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status in (401, 403, 404):
            raise HTTPException(
                404, "This model is not on Hugging Face, or it is private."
            ) from error
        raise HTTPException(502, "Hugging Face did not answer. Try again later.") from error


@router.get("/discover/files", dependencies=[Depends(require_owner_mode)])
def discover_chat_files(repo: str):
    """A repository's quantizations with size, memory need and whether each fits here."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat import model_discovery

    files = _repository_files(repo)
    vram, ram = _memory()
    files = model_discovery.with_fit(files, vram, ram)
    roots = [
        Path(root)
        for folder in ("llm", "vision")
        for root in shared.path_manager.get_model_folders(folder)
    ]
    for row in files["quantizations"]:
        row["installed"] = any(
            (root / Path(row["files"][0]["name"]).name).is_file() for root in roots
        )
    return dict(files, vision=bool(files["projectors"]), gpu_vram_bytes=vram, ram_bytes=ram)


class DiscoverDownloadRequest(BaseModel):
    repo: str
    quant: str
    vision: bool = True
    # "vision": a picture-reading model, kept with the vision models (Chat's Vision
    # reviewer, Image to prompt); "chat": a chat model.
    kind: str = "chat"


@router.post("/discover/download", dependencies=[Depends(require_owner_mode)])
def discover_chat_download(payload: DiscoverDownloadRequest):
    """Queue a quantization (all its split parts) and, for a vision model, its projector;
    the model remembers its projector so Chat's Auto projector finds it."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat import model_discovery
    from ruinedfooocus.server.routes.models import _require_online, start_download
    from ruinedfooocus.server.schemas import DownloadStartRequest

    _require_online()
    files = _repository_files(payload.repo)
    chosen = next((q for q in files["quantizations"] if q["quant"] == payload.quant), None)
    if chosen is None:
        raise HTTPException(404, f"{payload.repo} has no {payload.quant} file.")
    base = f"https://huggingface.co/{payload.repo}/resolve/{files['revision']}/"
    folder_key = "vision" if payload.kind == "vision" else "llm"
    started = []
    for row in chosen["files"]:
        result = start_download(
            DownloadStartRequest(
                url=base + row["name"],
                filename=Path(row["name"]).name,
                path_key=f"path_{folder_key}",
                sha256=row["sha256"],
            )
        )
        started.append(result)
    projector = None
    if payload.vision and files["projectors"]:
        row = files["projectors"][0]
        # Named after the repository: projectors of different models share names.
        projector = f"{payload.repo.split('/', 1)[1]}-{Path(row['name']).name}"
        started.append(
            start_download(
                DownloadStartRequest(
                    url=base + row["name"],
                    filename=projector,
                    path_key="path_vision",
                    sha256=row["sha256"],
                )
            )
        )
    first = Path(chosen["files"][0]["name"]).name
    folder = shared.path_manager.get_model_download_folder(folder_key)
    model_discovery.write_sidecar(Path(folder) / first, payload.repo, files["revision"], projector)
    return {"started": len(started), "model": first, "projector": projector}


def _published_reader(model: str) -> tuple[str, dict | None]:
    """(state, reader) of a chat model's own picture reader: "installed", "available" with
    {url, filename, bytes, sha256}, "none", or "unknown" when Hugging Face cannot be asked."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.chat import llama_vision, model_discovery
    from ruinedfooocus.features.chat.llama_models import local_models
    from ruinedfooocus.server.routes.system import _offline

    manager, settings = shared.path_manager, shared.settings.default_settings
    if llama_vision.projector_setting(settings) == "None":
        return "none", None  # Switched off by the user.
    path = next((Path(p) for name, p in local_models().items() if model in (name, str(p))), None)
    if llama_vision.reader_file(manager, settings, path or model):
        return "installed", None
    name = str(llama_vision.vision_entry(manager, path or model).get("mmproj") or "")
    listed = manager.DOWNLOADABLE_FILES.get("vision/" + Path(name).name) if name else None
    if listed:
        reader = {key: listed.get(key) for key in ("url", "filename", "sha256")}
        return "available", {**reader, "bytes": listed.get("size")}
    if path is None or not path.is_file():
        return "none", None
    if _offline():
        return "unknown", None
    try:
        found = model_discovery.find_projector(
            path, configured_cache_root(manager) / "popular", name
        )
    except Exception:  # Asked again the next time.
        return "unknown", None
    return ("available", found) if found else ("none", None)


@router.get("/reader", dependencies=[Depends(require_owner_mode)])
def get_picture_reader(model: str):
    """Whether a chat model can see with a picture reader of its own, and which installed
    model would describe pictures to it meanwhile."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat.llama_models import local_models

    state, reader = _published_reader(model)
    helper = _local_vlm_with_projector(local_models(), shared.path_manager)
    return {
        "state": state,
        "reader": {key: reader[key] for key in ("filename", "bytes")} if reader else None,
        "helper": Path(helper).name if helper else None,
    }


class ReaderDownloadRequest(BaseModel):
    model: str


@router.post("/reader/download", dependencies=[Depends(require_owner_mode)])
def download_picture_reader(payload: ReaderDownloadRequest):
    """Download the picture reader made for a chat model."""
    from ruinedfooocus.server.routes.models import _require_online, start_download
    from ruinedfooocus.server.schemas import DownloadStartRequest

    _require_online()
    state, reader = _published_reader(payload.model)
    if state == "unknown":
        raise HTTPException(502, "Hugging Face did not answer. Try again later.")
    if not reader:
        raise HTTPException(404, "No picture reader is published for this model.")
    return start_download(
        DownloadStartRequest(
            url=reader["url"],
            filename=reader["filename"],
            path_key="path_vision",
            sha256=reader["sha256"],
        )
    )


# Voice chat: the microphone fills the message box, replies may be read aloud.
MAX_VOICE_BYTES = 25 * 1024 * 1024  # About 13 minutes of 16 kHz mono WAV.


@router.get("/voice", dependencies=[Depends(require_owner_mode)])
def get_voice_status():
    from ruinedfooocus.features.chat import voice

    return voice.status()


@router.post("/voice/transcribe", dependencies=[Depends(require_owner_mode)])
async def transcribe_voice(
    request: Request,
    language: str | None = None,
    fallback: str | None = None,
    model: str | None = None,
):
    """Text of a recorded clip (the request body is the audio file itself).
    language: the main language or "auto" (found from the speech, mixed too);
    fallback: the app's language; model: a chosen recognition model, else Auto."""
    import tempfile
    import uuid

    from ruinedfooocus.features.chat import voice

    body = await read_body(request, MAX_VOICE_BYTES, "The recording is too long.")
    if not body:
        raise HTTPException(400, "No audio was recorded.")
    folder = Path(tempfile.gettempdir()) / "rf-voice"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"clip-{uuid.uuid4().hex}.wav"
    path.write_bytes(body)
    try:
        return await asyncio.to_thread(voice.transcribe, path, language, fallback, model)
    except voice.VoiceUnavailable as error:
        raise HTTPException(409, str(error)) from error
    except (RuntimeError, ValueError) as error:
        raise HTTPException(422, str(error)) from error
    finally:
        path.unlink(missing_ok=True)


class VoiceSpeakRequest(BaseModel):
    text: str
    language: str | None = None  # Main language for words with no clue of their own.
    model: str | None = None  # A chosen voice model, else the best for each language.
    voice: str | None = None  # "female", "male" or one of the model's voice ids.


@router.post("/voice/speak", dependencies=[Depends(require_owner_mode)])
async def speak_voice(payload: VoiceSpeakRequest):
    """WAV of a reply part read aloud by the installed text-to-speech model."""
    from fastapi.responses import Response

    from ruinedfooocus.features.chat import voice

    try:
        wav, facts = await asyncio.to_thread(
            voice.speak,
            payload.text,
            payload.language,
            model=payload.model,
            voice=payload.voice,
        )
    except voice.VoiceUnavailable as error:
        raise HTTPException(409, str(error)) from error
    except (RuntimeError, ValueError) as error:
        raise HTTPException(422, str(error)) from error
    return Response(
        wav,
        media_type="audio/wav",
        headers={"X-RF-Voice": json.dumps(facts), "Cache-Control": "no-store"},
    )


class MediaPreviewRequest(BaseModel):
    path: str


@router.post("/media-preview", dependencies=[Depends(require_owner_mode)])
async def media_preview(payload: MediaPreviewRequest):
    """A picture of a video (three frames) or 3D model (four views) Chat made, for
    the chat model to review after the job finished."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat import media_review
    from ruinedfooocus.integrations.media_paths import media_file_url, upload_folder

    source = _resolve_allowed_file(payload.path)
    # Beside attached pictures, so the review turn may attach it like one.
    folder = Path(upload_folder(shared.path_manager)) / "chat-reviews"
    try:
        picture = await asyncio.to_thread(media_review.preview, source, folder)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return {"path": str(picture), "url": media_file_url(picture)}
