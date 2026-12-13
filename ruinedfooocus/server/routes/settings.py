"""Settings, profiles, and folder configuration routes."""

from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException

from ruinedfooocus.server.auth import require_owner_mode
from ruinedfooocus.server.schemas import PathsUpdateRequest, ProfileActionRequest, SettingsUpdateRequest

router = APIRouter(prefix="/api/v1/settings", tags=["settings"])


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
    from ruinedfooocus.core.settings_schema import COMPUTE_CHOICES, XLLAMACPP_BACKENDS

    return {
        "active_profile": getattr(args, "settings", None) or "default",
        "profiles": _available_profiles(),
        "values": dict(shared.settings.default_settings),
        "locales": _available_locales(),
        "themes": [
            {"id": "dark", "name": "Obsidian Dark"},
            {"id": "light", "name": "Studio Light"},
            {"id": "soft", "name": "Soft Slate"},
            {"id": "monochrome", "name": "Monochrome"},
        ],
        "compute_choices": {k: list(v) for k, v in COMPUTE_CHOICES.items()},
        "xllamacpp_backends": list(XLLAMACPP_BACKENDS),
    }


@router.put("", dependencies=[Depends(require_owner_mode)])
def update_settings(payload: SettingsUpdateRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.settings_validation import validate_settings

    merged = dict(shared.settings.default_settings)
    merged.update(payload.values)
    try:
        validated = validate_settings(merged)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error

    for key, value in validated.items():
        if key in payload.values or shared.settings.default_settings.get(key) != value:
            shared.settings.default_settings[key] = value
    shared.settings.save_settings()
    return {
        "saved": True,
        "values": dict(shared.settings.default_settings),
    }


@router.post("/profiles", dependencies=[Depends(require_owner_mode)])
def manage_profile(payload: ProfileActionRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.arguments import args
    from ruinedfooocus.core.paths import settings_path
    from ruinedfooocus.core.profile_store import ensure_profile_folder, save_profile

    name = payload.name.strip()
    if not name or any(ch in name for ch in ("/", "\\", "..")):
        raise HTTPException(400, "Invalid profile name.")

    if payload.action == "create":
        target = settings_path(None if name == "default" else name)
        if target.exists():
            raise HTTPException(409, f"Profile '{name}' already exists.")
        folder = ensure_profile_folder(None if name == "default" else name)
        save_profile(folder, dict(shared.settings.default_settings), dict(shared.path_manager.paths))
        return {"profiles": _available_profiles(), "active_profile": getattr(args, "settings", None) or "default"}

    if payload.action == "switch":
        target = settings_path(None if name == "default" else name)
        if name != "default" and not target.exists():
            raise HTTPException(404, f"Profile '{name}' does not exist.")
        from ruinedfooocus.core.settings import SettingsManager
        from ruinedfooocus.features.generation.defaults import STARTUP_DEFAULTS

        args.settings = None if name == "default" else name
        shared.settings = SettingsManager(
            args.settings,
            defaults={**STARTUP_DEFAULTS, "theme": "dark", "OBP_preset": "Standard", "hint_chance": 25},
            on_change=shared.update_cfg,
        )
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
        target.unlink()
        try:
            target.parent.rmdir()
        except OSError:
            pass
        return {"profiles": _available_profiles()}

    raise HTTPException(400, f"Unknown profile action: {payload.action}")


@router.get("/paths", dependencies=[Depends(require_owner_mode)])
def get_paths():
    import ruinedfooocus.app.state as shared

    return {
        "paths": dict(shared.path_manager.paths),
        "model_paths": {k: str(v) for k, v in shared.path_manager.model_paths.items()},
        "archive_folders": list(shared.settings.default_settings.get("archive_folders", [])),
    }


@router.put("/paths", dependencies=[Depends(require_owner_mode)])
def update_paths(payload: PathsUpdateRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.config_io import save_json
    from ruinedfooocus.core.paths import data_path

    paths_file = data_path("settings", "paths.json")
    current = dict(shared.path_manager.paths)
    for key, value in payload.paths.items():
        if key == "archive_folders" and isinstance(value, list):
            shared.settings.default_settings["archive_folders"] = [str(Path(p)) for p in value if p]
            shared.settings.save_settings()
        elif isinstance(key, str):
            current[key] = value
    save_json(paths_file, current)
    return {"saved": True, "paths": current}
