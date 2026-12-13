"""Installed models, components, checkpoint tools, catalogue, and downloads."""

from pathlib import Path
import threading
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query

from ruinedfooocus.server.auth import require_owner_mode
from ruinedfooocus.server.schemas import (
    CheckpointToolRequest,
    ComponentOverridesRequest,
    DownloadStartRequest,
)
from ruinedfooocus.server.ws import ws_manager

router = APIRouter(prefix="/api/v1/models", tags=["models"])

_DOWNLOADS_LOCK = threading.RLock()
_DOWNLOADS: dict[str, dict] = {}
_DOWNLOAD_HANDLES: dict[str, object] = {}


def _preview_for_model(models_obj, kind: str, name: str, path: Path) -> str | None:
    from ruinedfooocus.core.model_cache import model_cache_file
    from ruinedfooocus.features.models.model_previews import SUFFIXES, local_preview, valid_preview
    from ruinedfooocus.integrations.media_paths import media_file_url

    local = local_preview(path)
    if local and Path(local).is_file():
        return media_file_url(local)
    cache_base = model_cache_file(models_obj, kind, name, source=path)
    for suffix in SUFFIXES:
        candidate = cache_base.with_suffix(suffix)
        if candidate.is_file() and valid_preview(candidate):
            return media_file_url(candidate)
    return None


@router.get("/installed", dependencies=[Depends(require_owner_mode)])
def list_installed_models(
    kind: str = Query("all", description="all | checkpoints | loras | embeddings | upscalers | controlnets"),
    q: str = Query("", description="Search filter"),
):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.paths import asset_path
    from ruinedfooocus.features.models.selection import model_label
    from ruinedfooocus.integrations.media_paths import media_file_url

    query = q.strip().casefold()
    items = []
    kinds = (
        ("checkpoints", "loras", "embeddings")
        if kind == "all"
        else (kind,)
        if kind in ("checkpoints", "loras", "embeddings")
        else ()
    )

    default_slugs = {
        "checkpoints": "image-model",
        "loras": "lora",
        "embeddings": "embedding",
    }

    for model_kind in kinds:
        default_img = asset_path(f"model-previews/{default_slugs[model_kind]}.jpeg")
        default_url = media_file_url(default_img) if default_img.is_file() else None
        for name in shared.models.get_names(model_kind):
            path_val = shared.models.get_file(model_kind, name)
            if path_val is None:
                continue
            path = Path(path_val)
            meta = shared.models.get_models_by_path(model_kind, path, fetch=False) or {}
            display_name = model_label(name, meta)
            family = shared.models.get_model_base(meta) if model_kind == "checkpoints" else None
            if query and query not in name.casefold() and query not in display_name.casefold():
                continue
            try:
                size_bytes = path.stat().st_size
            except OSError:
                size_bytes = None
            items.append(
                {
                    "kind": model_kind,
                    "name": name,
                    "display_name": display_name,
                    "family": family,
                    "path": str(path),
                    "size_bytes": size_bytes,
                    "preview_url": _preview_for_model(shared.models, model_kind, name, path) or default_url,
                    "trigger_words": meta.get("trainedWords") or [],
                    "civitai_name": meta.get("model", {}).get("name") if isinstance(meta.get("model"), dict) else None,
                }
            )

    if kind in ("all", "upscalers"):
        default_up = asset_path("model-previews/upscaler.jpeg")
        default_up_url = media_file_url(default_up) if default_up.is_file() else None
        for name in shared.path_manager.upscaler_filenames:
            if query and query not in name.casefold():
                continue
            items.append(
                {
                    "kind": "upscalers",
                    "name": name,
                    "display_name": name,
                    "family": None,
                    "path": name,
                    "size_bytes": None,
                    "preview_url": default_up_url,
                    "trigger_words": [],
                }
            )

    return {"items": items, "total": len(items)}


@router.get("/checkpoints/{name:path}/components", dependencies=[Depends(require_owner_mode)])
def get_checkpoint_components(name: str):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models.component_profiles import component_inventory, session_choices

    path = shared.models.get_file("checkpoints", name)
    if path is None:
        raise HTTPException(404, f"Checkpoint '{name}' is not installed.")
    path = Path(path)
    meta = shared.models.get_models_by_path("checkpoints", path, fetch=False) or {}
    family = shared.models.get_model_base(meta) or "Unknown"
    choices, identity = session_choices(path, shared.settings.default_settings)
    inventory = component_inventory(
        path, family, shared.settings.default_settings, shared.path_manager, choices
    )
    return {
        "checkpoint": name,
        "family": family,
        "identity": identity,
        "choices": choices,
        "inventory": inventory,
    }


@router.put("/checkpoints/{name:path}/components", dependencies=[Depends(require_owner_mode)])
def update_checkpoint_components(name: str, payload: ComponentOverridesRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models.component_profiles import (
        component_inventory,
        session_choices,
        update_choices,
    )

    path = shared.models.get_file("checkpoints", name)
    if path is None:
        raise HTTPException(404, f"Checkpoint '{name}' is not installed.")
    path = Path(path)
    meta = shared.models.get_models_by_path("checkpoints", path, fetch=False) or {}
    family = shared.models.get_model_base(meta) or "Unknown"
    _, identity = session_choices(path, shared.settings.default_settings)
    update_choices(shared.settings.default_settings, name, identity, payload.overrides)
    shared.settings.save_settings()
    choices, _ = session_choices(path, shared.settings.default_settings)
    inventory = component_inventory(
        path, family, shared.settings.default_settings, shared.path_manager, choices
    )
    return {"saved": True, "choices": choices, "inventory": inventory}


@router.post("/checkpoints/{name:path}/components/download", dependencies=[Depends(require_owner_mode)])
def download_checkpoint_components(name: str):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.preparation import PreparationRequest, preparation_service
    from ruinedfooocus.features.models.acquisition_actions import component_targets
    from ruinedfooocus.features.models.component_profiles import component_inventory, session_choices

    path = shared.models.get_file("checkpoints", name)
    if path is None:
        raise HTTPException(404, f"Checkpoint '{name}' is not installed.")
    path = Path(path)
    meta = shared.models.get_models_by_path("checkpoints", path, fetch=False) or {}
    family = shared.models.get_model_base(meta) or "Unknown"
    choices, _ = session_choices(path, shared.settings.default_settings)
    inventory = component_inventory(
        path, family, shared.settings.default_settings, shared.path_manager, choices
    )
    started = []
    for row in inventory.get("rows", []):
        if row.get("status") != "Missing":
            continue
        targets = component_targets(
            row, path, family, shared.settings.default_settings, shared.path_manager, choices
        )
        for target in targets:
            url = target.get("url")
            dest = target.get("destination")
            if not url or not dest:
                continue
            dl_id = _enqueue_download(
                url=url,
                destination=Path(dest),
                filename=Path(dest).name,
                expected_size=target.get("bytes"),
                sha256=target.get("sha256"),
            )
            started.append(dl_id)
    return {"started": started}


@router.post("/checkpoints/{name:path}/inspect", dependencies=[Depends(require_owner_mode)])
def inspect_checkpoint_weights(name: str):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models.checkpoint_tools import (
        check_weights,
        format_report,
        inspect_checkpoint,
    )

    path = shared.models.get_file("checkpoints", name)
    if path is None:
        raise HTTPException(404, f"Checkpoint '{name}' is not installed.")
    path = Path(path)
    meta = shared.models.get_models_by_path("checkpoints", path, fetch=False) or {}
    family = shared.models.get_model_base(meta) or "Unknown"
    report = inspect_checkpoint(path)
    checked = check_weights(path)
    return {
        "checkpoint": name,
        "family": family,
        "report": report,
        "checked": checked,
        "summary": format_report(report, family=family, checked=checked),
    }


@router.post("/checkpoints/{name:path}/convert", dependencies=[Depends(require_owner_mode)])
def convert_checkpoint_weights(name: str, payload: CheckpointToolRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models.checkpoint_tools import create_bf16_copy, create_fp16_copy

    path = shared.models.get_file("checkpoints", name)
    if path is None:
        raise HTTPException(404, f"Checkpoint '{name}' is not installed.")
    fn = create_bf16_copy if payload.target_dtype.lower() == "bf16" else create_fp16_copy
    try:
        output_path = fn(Path(path))
    except Exception as error:
        raise HTTPException(400, str(error)) from error
    shared.models.update_all_models()
    return {"output_path": str(output_path), "filename": Path(output_path).name}


@router.get("/catalogue", dependencies=[Depends(require_owner_mode)])
def get_model_catalogue(
    category: str = Query("all"),
    q: str = Query(""),
):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.model_catalogue import load_catalogue
    from ruinedfooocus.core.paths import asset_path
    from ruinedfooocus.integrations.media_paths import media_file_url

    entries, provenance = load_catalogue()
    query = q.strip().casefold()
    default_img = asset_path("model-previews/image-model.jpeg")
    default_url = media_file_url(default_img) if default_img.is_file() else None

    installed_checkpoints = set(shared.models.get_names("checkpoints"))
    installed_loras = set(shared.models.get_names("loras"))
    items = []
    for key, info in entries.items():
        path_key = info.get("path", "")
        cat = (
            "checkpoint"
            if "checkpoint" in path_key or "unet" in path_key
            else "lora"
            if "lora" in path_key
            else "upscaler"
            if "upscaler" in path_key
            else "component"
        )
        if category != "all" and cat != category:
            continue
        filename = info.get("filename", key)
        if query and query not in key.casefold() and query not in filename.casefold():
            continue
        installed = filename in installed_checkpoints or filename in installed_loras
        items.append(
            {
                "key": key,
                "name": key,
                "category": cat,
                "filename": filename,
                "path_key": path_key,
                "url": info.get("url"),
                "size_bytes": info.get("size"),
                "sha256": info.get("sha256"),
                "source": provenance.get(key),
                "installed": installed,
                "preview_url": default_url,
            }
        )
    return {"items": items, "total": len(items)}


def _enqueue_download(*, url: str, destination: Path, filename: str, expected_size=None, sha256=None):
    from ruinedfooocus.core.preparation import PreparationRequest, preparation_service

    dl_id = uuid.uuid4().hex[:12]
    record = {
        "id": dl_id,
        "filename": filename,
        "destination": str(destination),
        "url": url,
        "status": "downloading",
        "received_bytes": 0,
        "total_bytes": expected_size or 0,
        "bytes_per_sec": 0.0,
        "progress": 0.0,
        "error": None,
        "started_at": time.time(),
    }
    with _DOWNLOADS_LOCK:
        _DOWNLOADS[dl_id] = record

    def on_progress(received, total, bps):
        pct = float(received) / float(total) if total else 0.0
        with _DOWNLOADS_LOCK:
            rec = _DOWNLOADS.get(dl_id)
            if rec:
                rec["received_bytes"] = received
                rec["total_bytes"] = total or rec["total_bytes"]
                rec["bytes_per_sec"] = bps
                rec["progress"] = pct
        ws_manager.broadcast_sync(
            "download.progress",
            {
                "id": dl_id,
                "filename": filename,
                "received_bytes": received,
                "total_bytes": total,
                "bytes_per_sec": bps,
                "progress": pct,
            },
        )

    req = PreparationRequest(
        url,
        destination,
        expected_size=expected_size,
        sha256=sha256,
        model_root=destination.parent,
    )
    sub = preparation_service.submit(req, progress=on_progress)
    with _DOWNLOADS_LOCK:
        _DOWNLOAD_HANDLES[dl_id] = sub

    def watch():
        try:
            sub.result()
            with _DOWNLOADS_LOCK:
                if dl_id in _DOWNLOADS:
                    _DOWNLOADS[dl_id]["status"] = "completed"
                    _DOWNLOADS[dl_id]["progress"] = 1.0
            import ruinedfooocus.app.state as shared

            shared.models.update_all_models()
            ws_manager.broadcast_sync(
                "download.completed", {"id": dl_id, "filename": filename, "destination": str(destination)}
            )
        except Exception as error:
            status = "cancelled" if "Cancel" in type(error).__name__ else "failed"
            with _DOWNLOADS_LOCK:
                if dl_id in _DOWNLOADS:
                    _DOWNLOADS[dl_id]["status"] = status
                    _DOWNLOADS[dl_id]["error"] = str(error)
            ws_manager.broadcast_sync(
                f"download.{status}", {"id": dl_id, "filename": filename, "error": str(error)}
            )
        finally:
            with _DOWNLOADS_LOCK:
                _DOWNLOAD_HANDLES.pop(dl_id, None)

    threading.Thread(target=watch, name=f"rf-dl-{dl_id}", daemon=True).start()
    return dl_id


@router.get("/downloads", dependencies=[Depends(require_owner_mode)])
def list_downloads():
    with _DOWNLOADS_LOCK:
        return {"downloads": list(reversed(_DOWNLOADS.values()))}


@router.post("/downloads", dependencies=[Depends(require_owner_mode)])
def start_download(payload: DownloadStartRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.model_catalogue import load_catalogue

    url = payload.url
    path_key = payload.path_key
    filename = payload.filename
    expected_size = None
    sha256 = payload.sha256

    if payload.key:
        entries, _ = load_catalogue()
        entry = entries.get(payload.key)
        if entry is None:
            raise HTTPException(404, f"Catalogue entry '{payload.key}' not found.")
        url = entry["url"]
        path_key = entry["path"]
        filename = entry["filename"]
        expected_size = entry.get("size")
        sha256 = entry.get("sha256")

    if not url or not filename:
        raise HTTPException(400, "Provide a catalogue key or url + filename.")
    if Path(filename).name != filename or ".." in filename:
        raise HTTPException(400, "Invalid download filename.")

    dest_root = shared.path_manager.model_paths.get(path_key)
    if dest_root is None:
        raise HTTPException(400, f"Unknown model path key: {path_key}")
    dest = Path(dest_root).expanduser().resolve() / filename

    dl_id = _enqueue_download(
        url=url,
        destination=dest,
        filename=filename,
        expected_size=expected_size,
        sha256=sha256,
    )
    with _DOWNLOADS_LOCK:
        return {"download": _DOWNLOADS[dl_id]}


@router.delete("/downloads/{download_id}", dependencies=[Depends(require_owner_mode)])
def cancel_download(download_id: str):
    with _DOWNLOADS_LOCK:
        handle = _DOWNLOAD_HANDLES.get(download_id)
        rec = _DOWNLOADS.get(download_id)
    if rec is None:
        raise HTTPException(404, "Download not found.")
    if handle is not None:
        handle.cancel()
    return {"cancelled": True, "id": download_id}


@router.post("/refresh", dependencies=[Depends(require_owner_mode)])
def refresh_models():
    import ruinedfooocus.app.state as shared

    shared.models.update_all_models()
    return {
        "checkpoints": len(shared.models.get_names("checkpoints")),
        "loras": len(shared.models.get_names("loras")),
        "embeddings": len(shared.models.get_names("embeddings")),
    }
