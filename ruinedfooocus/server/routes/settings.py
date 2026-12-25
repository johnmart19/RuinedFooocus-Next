"""Settings, profiles, and folder configuration routes."""

import shutil
from pathlib import Path
from pydantic import BaseModel
from fastapi import APIRouter, Depends, HTTPException, Request

from ruinedfooocus.server.auth import require_owner_mode
from ruinedfooocus.server.schemas import (
    PathsUpdateRequest,
    ProfileActionRequest,
    SettingsUpdateRequest,
)

router = APIRouter(prefix="/api/v1/settings", tags=["settings"])


def _without_effect():
    """Compute settings that change nothing with the installed PyTorch."""
    import platform

    from ruinedfooocus.packaging.hardware_inventory import installed_torch_kind

    kind = installed_torch_kind()
    hidden = set()
    if kind in ("rocm", "xpu", "cpu"):
        hidden |= {"image_allocator", "image_cuda_graphs"}  # NVIDIA's.
    if kind == "rocm" and platform.system() == "Windows":
        hidden.add("image_pinned_memory")  # Always off there (comfy_compat).
    return hidden


def _compute_choices(choices):
    """The choices that work on this PC. Sage can be installed on demand when the active
    Torch build supports it."""
    from ruinedfooocus.backends.comfy.image_compute import ATTENTION_PACKAGES, _installed
    from ruinedfooocus.packaging import sage_attention

    hidden = _without_effect()
    result = {key: list(values) for key, values in choices.items() if key not in hidden}
    result["image_attention"] = [
        value
        for value in result.get("image_attention", [])
        if (
            sage_attention.supported()
            if value == "Sage"
            else value not in ATTENTION_PACKAGES or _installed(ATTENTION_PACKAGES[value])
        )
    ]
    return result


def _compute_fields():
    """The label and explanation of each compute setting, for the Settings page."""
    from ruinedfooocus.backends.comfy.image_compute import ADVANCED_CONTROLS, SETTING_LABELS

    return {
        key: {"label": label, "description": help_text}
        for key, label, help_text in (*ADVANCED_CONTROLS, *SETTING_LABELS)
    }


def _available_profiles():
    from ruinedfooocus.core.paths import data_path

    root = data_path("settings")
    profiles = ["default"]
    if root.is_dir():
        for entry in sorted(root.iterdir()):
            if entry.is_dir() and (entry / "settings.json").is_file() and entry.name != "default":
                profiles.append(entry.name)
    return profiles


def _available_locales():
    from ruinedfooocus.core.translation_manager import catalogue

    manifest = catalogue().manifest.get("locales", {})
    return [{"code": "auto", "name": "Auto (system language)"}] + [
        {"code": code, "name": item.get("name", code)} for code, item in manifest.items()
    ]


@router.get("", dependencies=[Depends(require_owner_mode)])
def get_settings():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.arguments import args
    from ruinedfooocus.core.profile_store import selected_profile
    from ruinedfooocus.core.settings_schema import (
        COMPUTE_CHOICES,
        ENUM_FIELDS,
        RAG_EMBEDDING_DEVICES,
        RAG_EMBEDDING_MODELS,
    )

    return {
        "active_profile": getattr(args, "settings", None) or "default",
        "next_launch_profile": selected_profile(None) or "default",
        "profiles": _available_profiles(),
        "values": dict(shared.settings.default_settings),
        "locales": _available_locales(),
        "compute_choices": _compute_choices(COMPUTE_CHOICES),
        "compute_fields": _compute_fields(),
        "rag_embedding_models": list(RAG_EMBEDDING_MODELS),
        **_document_search(shared.settings.default_settings.get("rag_embedding_model")),
        "rag_embedding_devices": list(RAG_EMBEDDING_DEVICES),
        "reasoning_choices": {
            "chat_mode": list(ENUM_FIELDS["llm_chat_reasoning_mode"]),
            "chat_effort": list(ENUM_FIELDS["llm_chat_reasoning_effort"]),
            "rewrite_mode": [v for v in ENUM_FIELDS["llm_rewrite_reasoning_mode"] if v is not None],
            "rewrite_effort": list(ENUM_FIELDS["llm_rewrite_reasoning_effort"]),
        },
    }


@router.put("", dependencies=[Depends(require_owner_mode)])
def update_settings(payload: SettingsUpdateRequest, request: Request):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.settings_validation import refuse_unknown, validate_settings

    merged = dict(shared.settings.default_settings)
    merged.update(payload.values)
    try:
        refuse_unknown(payload.values, shared.settings.default_settings)
        validated = validate_settings(merged)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error

    for key, value in validated.items():
        if key in payload.values or shared.settings.default_settings.get(key) != value:
            shared.settings.default_settings[key] = value
    shared.settings.save_settings()
    launch = getattr(request.app.state, "rf_launch", {})
    if "startup_mcp" in payload.values and launch.get("api"):
        launch["mcp"] = bool(validated["startup_mcp"])
    return {
        "saved": True,
        "values": dict(shared.settings.default_settings),
    }


class ServiceKeyRequest(BaseModel):
    key: str = ""  # empty removes the saved key


def _service_key(payload):
    """The key as sent, or a refusal: anything was saved, and answered with success."""
    import re

    key = payload.key.strip()
    if key and not re.fullmatch(r"[A-Za-z0-9_.\-]{8,256}", key):
        raise HTTPException(
            400, "This doesn't look like a key. Copy it again from the website, without spaces."
        )
    return key


@router.get("/civitai-key", dependencies=[Depends(require_owner_mode)])
def get_civitai_key():
    """Whether a Civitai API key is saved; the key itself is never returned."""
    from ruinedfooocus.core import secrets

    return {"saved": bool(secrets.get(secrets.CIVITAI))}


@router.put("/civitai-key", dependencies=[Depends(require_owner_mode)])
def put_civitai_key(payload: ServiceKeyRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core import secrets
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.models import popular_models

    secrets.put(secrets.CIVITAI, _service_key(payload))
    # Files that needed a login are checked again with the new key.
    popular_models.forget_login_results(configured_cache_root(shared.path_manager) / "popular")
    return {"saved": bool(secrets.get(secrets.CIVITAI))}


@router.get("/huggingface-token", dependencies=[Depends(require_owner_mode)])
def get_huggingface_token():
    """Whether a Hugging Face token is saved; the token itself is never returned."""
    from ruinedfooocus.core import secrets

    return {"saved": bool(secrets.get(secrets.HUGGINGFACE))}


@router.put("/huggingface-token", dependencies=[Depends(require_owner_mode)])
def put_huggingface_token(payload: ServiceKeyRequest):
    from ruinedfooocus.core import secrets

    secrets.put(secrets.HUGGINGFACE, _service_key(payload))
    return {"saved": bool(secrets.get(secrets.HUGGINGFACE))}


@router.post("/profiles", dependencies=[Depends(require_owner_mode)])
def manage_profile(payload: ProfileActionRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.arguments import args
    from ruinedfooocus.core.paths import settings_path
    from ruinedfooocus.core.profile_store import (
        ensure_profile_folder,
        profile_name,
        save_profile,
        selected_profile,
        use_next_launch,
    )

    name = payload.name.strip()
    if not name or ".." in name or len(name) > 80:
        raise HTTPException(400, "Invalid profile name.")
    try:
        profile_name(name)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error

    if payload.action == "create":
        target = settings_path(None if name == "default" else name)
        if target.exists():
            raise HTTPException(409, f"Profile '{name}' already exists.")
        folder = ensure_profile_folder(None if name == "default" else name)
        save_profile(
            folder, dict(shared.settings.default_settings), dict(shared.path_manager.paths)
        )
        return {
            "profiles": _available_profiles(),
            "active_profile": getattr(args, "settings", None) or "default",
        }

    if payload.action == "switch":
        target = settings_path(None if name == "default" else name)
        if name != "default" and not target.exists():
            raise HTTPException(404, f"Profile '{name}' does not exist.")
        from ruinedfooocus.core import access_store
        from ruinedfooocus.core.settings import SettingsManager
        from ruinedfooocus.features.generation.defaults import STARTUP_DEFAULTS

        access_store.keep_for_this_run()
        args.settings = None if name == "default" else name
        shared.settings.become(
            SettingsManager(
                args.settings,
                defaults={
                    **STARTUP_DEFAULTS,
                    "theme": "dark",
                    "OBP_preset": "Standard",
                },
                on_change=shared.update_cfg,
            )
        )
        # Its own folders too: before, the old profile's stayed in use and a change
        # to them was written into the old profile.
        shared.path_manager.name = args.settings
        shared.path_manager.set_settings_path(args.settings)
        shared.path_manager.paths = shared.path_manager.load_paths()
        _use_folders(shared)
        return {
            "active_profile": name,
            "profiles": _available_profiles(),
            "values": dict(shared.settings.default_settings),
        }

    if payload.action == "delete":
        if name == "default":
            raise HTTPException(400, "Cannot delete the default profile.")
        target = settings_path(name)
        if not target.exists():
            raise HTTPException(404, f"Profile '{name}' not found.")
        if name == getattr(args, "settings", None):
            raise HTTPException(400, "This profile is in use. Switch to another one first.")
        if selected_profile(None) == name:
            use_next_launch(None)
        # With its folder list and Chat memories: a new profile of this name must not
        # find them.
        shutil.rmtree(target.parent)
        return {"profiles": _available_profiles()}

    if payload.action == "use_next_launch":
        try:
            use_next_launch(None if name == "default" else name)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        return {
            "next_launch_profile": selected_profile(None) or "default",
            "profiles": _available_profiles(),
        }

    raise HTTPException(400, f"Unknown profile action: {payload.action}")


def _fmt_path_value(val) -> str:
    if isinstance(val, (list, tuple)):
        return ", ".join(str(x) for x in val)
    return str(val)


@router.get("/paths", dependencies=[Depends(require_owner_mode)])
def get_paths():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.model_folders import media_roots
    from ruinedfooocus.core.paths import APP_ROOT, data_path
    from ruinedfooocus.features.models.folder_settings import describe

    resolve = shared.path_manager.get_abspath

    def _folder(key, value):
        """The folder, or where this type is really kept: models/loras is the older place
        for what is now in models/images/loras, and need not exist."""
        folder = Path(resolve(value))
        if not key.startswith("path_") or folder.exists():
            return str(folder)
        if folder != Path(resolve(f"../models/{folder.name}/")):
            return str(folder)
        kept = [str(root) for root in media_roots(key[5:], resolve) if Path(root).is_dir()]
        return " + ".join(kept) or str(folder)

    def _resolve_entry(key, val):
        if isinstance(val, (list, tuple)):
            return [_folder(key, x) for x in val]
        return _folder(key, val)

    resolved = {
        k: _fmt_path_value(_resolve_entry(k, v)) for k, v in shared.path_manager.paths.items()
    }
    return {
        "app_root": str(APP_ROOT),
        "data_root": str(data_path()),
        "paths": dict(shared.path_manager.paths),
        # What the Settings page shows: one line for each folder, with its media.
        "folders": describe(shared.path_manager),
        "resolved_paths": resolved,
        "editable_paths": {k: _fmt_path_value(v) for k, v in shared.path_manager.paths.items()},
        "model_paths": {k: _fmt_path_value(v) for k, v in shared.path_manager.model_paths.items()},
        "archive_folders": list(shared.settings.default_settings.get("archive_folders", [])),
    }


def _use_folders(shared):
    """Find models in the path manager's current folders."""
    from ruinedfooocus.backends.comfy.model_paths import register_image_model_paths
    from ruinedfooocus.features.chat.llama_models import invalidate_model_catalogue

    shared.path_manager.model_paths = shared.path_manager.get_model_paths()
    shared.path_manager.refresh_upscalers()
    try:
        register_image_model_paths(shared.path_manager)
    except Exception as error:
        print(f"Could not hand the model folders to ComfyUI: {error}")
    shared.models.set_folders(shared.path_manager)
    shared.models.update_all_models()
    invalidate_model_catalogue()


@router.put("/paths", dependencies=[Depends(require_owner_mode)])
def update_paths(payload: PathsUpdateRequest):
    import ruinedfooocus.app.state as shared

    from ruinedfooocus.features.models.folder_settings import changed_paths, sorts_new_folder

    changes = dict(payload.paths)
    archive = changes.pop("archive_folders", None)
    try:
        current = changed_paths(shared.path_manager, changes)
    except (ValueError, OSError) as error:
        raise HTTPException(400, str(error)) from error
    if isinstance(archive, list):
        shared.settings.default_settings["archive_folders"] = [str(Path(p)) for p in archive if p]
        shared.settings.save_settings()
    sorts = False
    if changes:
        before = dict(shared.path_manager.paths)
        shared.path_manager.paths = current
        shared.path_manager.save_paths()
        _use_folders(shared)
        sorts = sorts_new_folder(shared.path_manager, before, current)
    # sorts: the models in the new folder move into folders by media inside it.
    return {"saved": True, "paths": current, "sorts": sorts}


def _document_search(selected):
    """The document search models to choose from, and the one Auto takes now."""
    from ruinedfooocus.app.arguments import args
    from ruinedfooocus.features.chat.embedding_models import choices, resolve

    try:
        return {
            "rag_embedding_choices": choices(selected),
            "rag_embedding_auto": resolve(None, offline=bool(getattr(args, "offline", False))),
        }
    except Exception as error:  # An unreadable folder must not take the whole page away.
        print(f"[Chat] Document search models could not be listed: {error}")
        return {"rag_embedding_choices": [], "rag_embedding_auto": None}
