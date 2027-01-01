"""Installed models, components, checkpoint tools, optimizer, catalogue, popular lists, and downloads."""

from contextlib import contextmanager
import json
import logging
from pathlib import Path
import os
import re
import threading
import time
import uuid

from pydantic import BaseModel
from fastapi import APIRouter, Depends, HTTPException, Query

from fastapi import Request

from ruinedfooocus.server.auth import require_auth, require_owner_mode, session_role
from ruinedfooocus.server.schemas import (
    CheckpointToolRequest,
    ComponentOverridesRequest,
    DownloadStartRequest,
    PopularDownloadRequest,
)
from ruinedfooocus.server.ws import ws_manager

router = APIRouter(prefix="/api/v1/models", tags=["models"])
_LOG = logging.getLogger(__name__)

_DOWNLOADS_LOCK = threading.RLock()
_DOWNLOADS: dict[str, dict] = {}
_MANAGED_CANCEL = {}


def begin_managed_download(label, cancel, *, byte_progress=False):
    """Track a cancellable package operation that manages its own files."""
    dl_id = uuid.uuid4().hex[:12]
    record = dict(
        id=dl_id,
        filename=label,
        destination="",
        url="",
        status="downloading",
        queued=True,
        can_pause=False,
        received_bytes=0,
        total_bytes=0,
        bytes_per_sec=0,
        progress=0,
        error=None,
    )
    with _DOWNLOADS_LOCK:
        _DOWNLOADS[dl_id] = record
        _MANAGED_CANCEL[dl_id] = cancel
    ws_manager.broadcast_sync("download.queued", dict(record))

    def report(status):
        phase = status.get("phase", "downloading")
        received, total = status.get("bytes") or 0, status.get("size") or 0
        count = status.get("total") or 0
        done = status.get("done") or 0
        progress = (done + (received / total if total else 0)) / count if count else 0
        if byte_progress:
            received, total = done, count
            progress = received / total if total else 0
        state = {"ready": "completed", "failed": "failed", "cancelled": "cancelled"}.get(phase)
        with _DOWNLOADS_LOCK:
            if dl_id not in _MANAGED_CANCEL:
                return
            if status.get("name"):
                # The file being fetched, not just "Workflow dependencies".
                record["filename"] = f"{label}: {status['name']}"
            record.update(
                queued=False,
                received_bytes=received,
                total_bytes=total,
                bytes_per_sec=status.get("speed") or 0,
                progress=1 if state == "completed" else min(1, progress),
                error=status.get("error"),
                status=state or "downloading",
            )
            if state:
                _MANAGED_CANCEL.pop(dl_id, None)
            snapshot = dict(record)
        ws_manager.broadcast_sync(f"download.{state or 'progress'}", snapshot)

    return dl_id, report


def start_tracked_installer(label, install, status):
    cancelled = threading.Event()
    done = threading.Event()

    def stop():
        cancelled.set()
        return True

    dl_id, report = begin_managed_download(label, stop, byte_progress=True)

    def work():
        try:
            install(cancelled.is_set)
        except Exception:
            pass  # The installer records its error.
        finally:
            done.set()

    def watch():
        previous = None
        while not done.wait(0.5):
            current = status()
            if current != previous:
                report(current)
                previous = current
        final = status()
        if final.get("phase") not in ("ready", "failed", "cancelled"):
            final = {"phase": "failed", "error": "Installer stopped before publishing a runtime."}
        if cancelled.is_set() and final["phase"] != "ready":
            final = {"phase": "cancelled"}
        report(final)

    threading.Thread(target=work, name=f"rf-install-{dl_id}", daemon=True).start()
    threading.Thread(target=watch, name=f"rf-track-{dl_id}", daemon=True).start()
    return dl_id


@contextmanager
def managed_job_download(label, cancelled, *, byte_progress=False):
    """Create the Downloads entry when job preparation first reports a transfer."""
    track = None
    first = threading.Lock()

    def stop():
        cancelled.set()
        return True

    def report(status):
        nonlocal track
        with first:  # Files of one job come from several threads: one entry for them all.
            if track is None:
                _, track = begin_managed_download(label, stop, byte_progress=byte_progress)
        track(status)

    try:
        yield report
    except Exception as error:
        if track is not None:
            track(
                {"phase": "cancelled"}
                if cancelled.is_set()
                else {"phase": "failed", "error": str(error)}
            )
        raise
    else:
        if track is not None:
            track({"phase": "cancelled" if cancelled.is_set() else "ready"})


_DOWNLOAD_HANDLES: dict[str, object] = {}
_DOWNLOAD_SPECS: dict[str, dict] = {}
# What Retry fetches again for a failed download (same entry, same owners).
_RETRY_SPECS: dict[str, dict] = {}

# Unfinished model downloads survive a restart: they are kept in a small file and come
# back paused ("interrupted"); Resume continues from the bytes already on disk.
_PENDING_FILE = "downloads-pending.json"
_PENDING_STATE = {"restored": False, "saver": None, "last": None}


def _pending_path():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root

    return configured_cache_root(getattr(shared, "path_manager", None)) / _PENDING_FILE


def _pending_snapshot():
    with _DOWNLOADS_LOCK:
        rows = []
        for dl_id, spec in _DOWNLOAD_SPECS.items():
            rec = _DOWNLOADS.get(dl_id)
            if rec is None or rec["status"] not in ("downloading", "paused"):
                continue
            rows.append(
                dict(
                    id=dl_id,
                    url=spec["url"],
                    destination=str(spec["destination"]),
                    filename=spec["filename"],
                    expected_size=spec["expected_size"],
                    sha256=spec["sha256"],
                    model_root=str(spec["model_root"]) if spec.get("model_root") else None,
                    total_bytes=rec.get("total_bytes") or 0,
                )
            )
            # The downloads this file is a part of: stopping them still stops it
            # after a restart. A file asked for on its own has no "parents".
            if "parents" in rec:
                rows[-1]["parents"] = list(rec["parents"])
        return rows


def _save_pending_loop():
    """Write the unfinished downloads whenever they change (checked every 2 s)."""
    while True:
        time.sleep(2.0)
        try:
            rows = _pending_snapshot()
            text = json.dumps(rows, sort_keys=True)
            if text == _PENDING_STATE["last"]:
                continue
            path = _pending_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, path)
            _PENDING_STATE["last"] = text
        except Exception:  # Saving is best effort; a download never fails for it.
            pass


def _ensure_pending_saver():
    if _PENDING_STATE["saver"] is None:
        _PENDING_STATE["saver"] = threading.Thread(
            target=_save_pending_loop, name="rf-downloads-saver", daemon=True
        )
        _PENDING_STATE["saver"].start()


def _partial_bytes(url, destination):
    """Bytes of an interrupted download already on disk (0 when none can resume)."""
    from types import SimpleNamespace

    from ruinedfooocus.core.preparation import preparation_service

    try:
        staging = preparation_service._staging_directory(
            SimpleNamespace(destination=Path(destination), url=url)
        )
        from ruinedfooocus.core.preparation import hub_partials

        parts = [staging / name for name in ("artifact.part", "hub-http.part")]
        parts += hub_partials(staging)
        return max((part.stat().st_size for part in parts if part.is_file()), default=0)
    except Exception:
        return 0


def restore_interrupted_downloads():
    """Bring back downloads the app was closed during, paused and marked interrupted."""
    with _DOWNLOADS_LOCK:
        if _PENDING_STATE["restored"]:
            return
        _PENDING_STATE["restored"] = True
    _ensure_pending_saver()
    try:
        rows = json.loads(_pending_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    for row in rows if isinstance(rows, list) else []:
        try:
            destination = Path(row["destination"])
            if destination.is_file():
                continue  # It finished after all.
            received = _partial_bytes(row["url"], destination)
            total = int(row.get("total_bytes") or row.get("expected_size") or 0)
            record = dict(
                id=row["id"],
                filename=row["filename"],
                destination=str(destination),
                url=row["url"],
                status="paused",
                interrupted=True,
                queued=False,
                received_bytes=received,
                total_bytes=total,
                bytes_per_sec=0.0,
                progress=received / total if total else 0.0,
                error=None,
                started_at=time.time(),
            )
            # An older snapshot has no owners: its files count as asked for on their
            # own (never stopped with another download), as ownership is not guessed.
            parents = row.get("parents")
            if isinstance(parents, list) and all(isinstance(item, str) for item in parents):
                record["parents"] = list(parents)
            spec = dict(
                url=row["url"],
                destination=destination.resolve(),
                filename=row["filename"],
                expected_size=row.get("expected_size"),
                sha256=row.get("sha256"),
                model_root=Path(row["model_root"]) if row.get("model_root") else None,
            )
        except (KeyError, TypeError, ValueError):
            continue
        with _DOWNLOADS_LOCK:
            if row["id"] not in _DOWNLOADS:
                _DOWNLOADS[row["id"]] = record
                _DOWNLOAD_SPECS[row["id"]] = spec


_PAUSING_IDS: set[str] = set()
_ARTWORK_LOCK = threading.Lock()
_ARTWORK_ACTIVE: set[tuple[str, str, str, str]] = set()


def _local_category_files(manager, category: str) -> list[tuple[str, Path]]:
    """(name, full path) of each file in a component category, the first of each name."""
    from ruinedfooocus.core.model_formats import NATIVE_STATE_DICT_SUFFIXES

    exts = {*NATIVE_STATE_DICT_SUFFIXES, ".gguf", ".pth", ".pt", ".bin", ".onnx"}
    seen, items = set(), []
    try:
        folders = manager.get_model_folders(category)
    except Exception:
        return []
    for folder in folders:
        try:
            for name in manager.get_model_filenames(folder, extensions=exts):
                if name not in seen:
                    seen.add(name)
                    items.append((name, Path(folder) / name))
        except Exception:
            continue
    return items


def _preview_for_model(
    models_obj,
    kind: str,
    name: str,
    path: Path,
    family: str | None = None,
    cache_root: Path | None = None,
) -> str | None:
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
    if kind == "checkpoints" and cache_root is not None:
        try:
            from ruinedfooocus.features.models.catalogue_previews import template_preview

            tpl_img = template_preview(family, cache_root, filename=path.name)
            if tpl_img and Path(tpl_img).is_file():
                return media_file_url(tpl_img)
        except Exception:
            pass
    return None


def _mature_preview(meta, path):
    """Whether Civitai has no picture for this model rated for everyone (levels 1 and 2):
    its preview is blurred until pointed at. The user's own preview file is shown as it is."""
    from ruinedfooocus.features.models.model_previews import local_preview

    levels = [
        image.get("nsfwLevel") or 1
        for image in meta.get("images") or []
        if isinstance(image, dict) and image.get("type", "image") == "image"
    ]
    return bool(levels) and min(levels) > 2 and not local_preview(path)


GUEST_KINDS = ("checkpoints", "loras", "embeddings")


@router.get("/loras/fit", dependencies=[Depends(require_auth)])
def lora_fit(checkpoint: str = Query(...)):
    """For each installed LoRA: "fits", "no" or "unknown" on this model, read from the
    files with ComfyUI's LoRA key map (see features/models/lora_compat.py)."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation.comfy_templates import native_class
    from ruinedfooocus.features.models import lora_compat

    checkpoint_path = shared.models.get_file("checkpoints", checkpoint)
    if checkpoint_path is None:
        # Not downloaded yet (a new install's default model): nothing to compare.
        names = shared.models.get_names("loras")
        return {
            "checkpoint": checkpoint,
            "model_class": None,
            "loras": dict.fromkeys(names, lora_compat.UNKNOWN),
        }
    try:
        model_class = native_class(checkpoint_path)
    except Exception:
        model_class = None
    result = {}
    for name in shared.models.get_names("loras"):
        path = shared.models.get_file("loras", name)
        if path is None or not str(path).lower().endswith(".safetensors"):
            result[name] = lora_compat.UNKNOWN
            continue
        metadata = shared.models.get_models_by_path("loras", Path(path), fetch=False) or {}
        result[name] = lora_compat.fit(
            checkpoint_path, path, checkpoint_class=model_class, lora_metadata=metadata
        )
    return {"checkpoint": checkpoint, "model_class": model_class, "loras": result}


@router.get("/loras/notes", dependencies=[Depends(require_auth)])
def lora_notes(name: str = Query(...)):
    """What the maker says about using an installed LoRA: outfits, strength and notes."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models.lora_notes import notes

    if name not in shared.models.get_names("loras"):
        raise HTTPException(404, "This LoRA is not installed.")
    return notes(shared.models, name)


@router.get("/installed", dependencies=[Depends(require_auth)])
def list_installed_models(
    request: Request,
    kind: str = Query(
        "all",
        description=(
            "all | checkpoints | loras | embeddings | upscalers | controlnets | vae | "
            "text_encoders | clip_vision | model_patches | hypernetworks | audio_encoders | "
            "frame_interpolation | chat | audio_cpp | chat_vision | chat_speed | tools"
        ),
    ),
    q: str = Query("", description="Search filter"),
    media: str = Query("all", description="all | images | video | audio | 3d | chat"),
):
    # Guests pick models, LoRAs and embeddings to generate with; nothing else, and no paths.
    guest = bool(getattr(request.app.state, "guest", False)) or session_role(request) == "guest"
    if guest and kind not in ("all", *GUEST_KINDS):
        return {"items": [], "total": 0}
    items = installed_items(kind, q, media)
    if not guest:
        items += _helper_files(kind, q, media)
    # A LoRA Civitai doesn't know: the family the last Model Library scan read from it.
    if any(item["kind"] == "loras" and not item["family"] for item in items):
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.features.models.lora_compat import lora_family
        from ruinedfooocus.features.models.model_library import last_result

        scanned = (last_result(shared.path_manager) or {}).get("items", ())
        families = {row["path"]: row.get("family") for row in scanned}
        for item in items:
            if item["kind"] == "loras" and not item["family"]:
                # Else the base model the training tool wrote into the file.
                item["family"] = families.get(item["path"]) or lora_family(item["path"])
    if guest:
        items = [{**item, "path": item["name"]} for item in items if item["kind"] in GUEST_KINDS]
    return {"items": items, "total": len(items)}


def _helper_files(kind, q, media):
    """Model files that belong to other models or tools: Chat's vision and speed-up parts,
    background removal and face finding. Listed so that everything on the disk is seen."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat.gguf_metadata import is_projector
    from ruinedfooocus.features.chat.gguf_split import part_names
    from ruinedfooocus.features.chat.llama_models import local_models

    found = []
    if media in ("all", "chat"):
        whole = [Path(path) for path in local_models().values()]
        listed = {path.with_name(name) for path in whole for name in part_names(path)}
        for key in ("path_llm", "path_vision"):
            folders = shared.path_manager.paths.get(key) or []
            for folder in [folders] if isinstance(folders, str) else folders:
                for path in shared.path_manager.get_abspath(folder).rglob("*.gguf"):
                    path = path.resolve()
                    if path not in listed:
                        listed.add(path)
                        found.append(("chat_vision" if is_projector(path) else "chat_speed", path))
    if media in ("all", "images"):
        for category in ("background_removal", "detection"):
            for _name, path in _local_category_files(shared.path_manager, category):
                found.append(("tools", path))
    rows = []
    for item_kind, path in sorted(found, key=lambda row: (row[0], row[1].name.casefold())):
        if kind not in ("all", item_kind) or q.strip().casefold() not in path.name.casefold():
            continue
        try:
            size = path.stat().st_size
        except OSError:  # Moved or deleted meanwhile.
            continue
        rows.append(
            {
                "kind": item_kind,
                "name": path.name,
                "display_name": path.name,
                "family": None,
                "path": str(path),
                "size_bytes": size,
                "preview_url": None,
                "trigger_words": [],
                "media": "images" if item_kind == "tools" else "chat",
            }
        )
    return rows


def installed_items(kind="all", q="", media="all"):
    """Every installed model file the Models page lists, with kind, family, media,
    size and path (also read by Settings > Model Library)."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.chat.llama_models import local_models as local_chat_models
    from ruinedfooocus.features.chat.gguf_metadata import chat_family
    from ruinedfooocus.features.chat.gguf_split import part_names, whole_name
    from ruinedfooocus.features.models.library_files import audio_models, whole_model
    from ruinedfooocus.features.models.selection import clean_trigger_words, model_label

    query = q.strip().casefold()
    items = []
    model_handler_kinds = (
        ("checkpoints", "loras", "embeddings")
        if kind == "all"
        else (kind,)
        if kind in ("checkpoints", "loras", "embeddings")
        else ()
    )

    from ruinedfooocus.core.cache_contract import configured_cache_root

    cache_root = configured_cache_root(shared.path_manager)
    for model_kind in model_handler_kinds:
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
                    "family": family
                    if model_kind == "checkpoints"
                    # A LoRA's or embedding's base model (Civitai's, when known).
                    else meta.get("baseModel"),
                    "path": str(path),
                    "size_bytes": size_bytes,
                    "preview_url": _preview_for_model(
                        shared.models,
                        model_kind,
                        name,
                        path,
                        family=family,
                        cache_root=cache_root,
                    ),
                    "mature_preview": _mature_preview(meta, path),
                    "trigger_words": clean_trigger_words(meta.get("trainedWords")),
                    "civitai_name": meta.get("model", {}).get("name")
                    if isinstance(meta.get("model"), dict)
                    else None,
                }
            )

    path_collections = [
        ("upscalers", "upscale_models"),
        ("controlnets", "controlnet"),
        ("vae", "vae"),
        ("text_encoders", "clip"),
        ("clip_vision", "clip_vision"),
        ("model_patches", "model_patches"),
        ("hypernetworks", "hypernetworks"),
        ("audio_encoders", "audio_encoders"),
        ("frame_interpolation", "frame_interpolation"),
    ]
    for col_kind, category in path_collections:
        if kind not in ("all", col_kind):
            continue
        for name, file_path in _local_category_files(shared.path_manager, category):
            if query and query not in name.casefold():
                continue
            try:
                size_bytes = file_path.stat().st_size
            except OSError:
                size_bytes = None
            items.append(
                {
                    "kind": col_kind,
                    "name": name,
                    "display_name": Path(name).name,
                    "family": None,
                    "path": str(file_path),
                    "size_bytes": size_bytes,
                    # The page shows the medium's icon.
                    "preview_url": None,
                    "trigger_words": [],
                }
            )

    if kind in ("all", "chat"):
        for name, chat_path in local_chat_models().items():
            if query and query not in name.casefold():
                continue
            p = Path(chat_path)
            try:
                size = whole_model(p, [p.with_name(part) for part in part_names(p)[1:]])
            except OSError:
                size = {"size_bytes": None}
            items.append(
                {
                    "kind": "chat",
                    "name": name,
                    "display_name": whole_name(name),
                    "family": chat_family(p),
                    "path": str(p),
                    **size,
                    # The page shows the medium's icon.
                    "preview_url": None,
                    "trigger_words": [],
                }
            )

    if kind in ("all", "audio_cpp"):
        try:
            items += [
                row
                for row in audio_models()
                if not query or query in f"{row['name']} {row['display_name']}".casefold()
            ]
        except Exception as error:  # A broken package must not empty the page.
            print(f"Could not list the audio models: {error}")

    from ruinedfooocus.features.models.model_media import file_media, template_file_media

    try:
        by_template = template_file_media()
    except Exception:
        by_template = {}
    for item in items:
        item["media"] = (
            {"chat": "chat", "audio_cpp": "audio"}[item["kind"]]
            if item["kind"] in ("chat", "audio_cpp")
            else file_media(item["path"], family=item.get("family"), template_files=by_template)
        )
    if media and media != "all":
        items = [item for item in items if item["media"] == media]
    for item in items:
        if item["kind"] == "checkpoints" and item["media"] == "images":
            item["edit_only"] = _edit_only(item["path"])
    return items


def _edit_only(path):
    from ruinedfooocus.features.generation import comfy_templates

    try:
        return comfy_templates.edit_only(path)
    except Exception:  # No template data: the badge is left out.
        return False


def _slot_choices(choices, rows):
    """The saved choices for slots this checkpoint has."""
    keys = {row["key"] for row in rows}
    return {key: value for key, value in choices.items() if key in keys}


def _checkpoint(name) -> tuple[Path, str]:
    """(file, family) of an installed checkpoint; 404 without one."""
    import ruinedfooocus.app.state as shared

    path = shared.models.get_file("checkpoints", name)
    if path is None:
        raise HTTPException(404, f"Checkpoint '{name}' is not installed.")
    meta = shared.models.get_models_by_path("checkpoints", Path(path), fetch=False) or {}
    return Path(path), shared.models.get_model_base(meta) or "Unknown"


@router.get("/checkpoints/{name:path}/components", dependencies=[Depends(require_owner_mode)])
def get_checkpoint_components(name: str):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models.component_candidates import installed_candidates
    from ruinedfooocus.features.models.component_profiles import (
        component_inventory,
        session_choices,
    )

    path, family = _checkpoint(name)
    choices, identity = session_choices(path, shared.settings.default_settings)
    inventory = component_inventory(
        path, family, shared.settings.default_settings, shared.path_manager
    )
    rows = inventory.get("rows", [])
    choices = _slot_choices(choices, rows)
    candidates = {}
    for row in rows:
        key = row.get("key")
        if key and not row.get("locked"):
            try:
                candidates[key] = list(
                    installed_candidates(key, shared.path_manager, companion_rows=rows)
                )
            except Exception:
                candidates[key] = []
    return {
        "checkpoint": name,
        "family": family,
        "identity": identity,
        "choices": choices,
        "inventory": inventory,
        "candidates": candidates,
    }


@router.put("/checkpoints/{name:path}/components", dependencies=[Depends(require_owner_mode)])
def update_checkpoint_components(name: str, payload: ComponentOverridesRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models.component_profiles import (
        component_inventory,
        session_choices,
        update_choices,
    )

    path, family = _checkpoint(name)
    before, identity = session_choices(path, shared.settings.default_settings)
    from ruinedfooocus.features.models.component_candidates import validate_inventory
    from ruinedfooocus.features.models.component_profiles import PROFILE_KEY

    try:
        # A choice that cannot run is refused here, before a picture is asked for. Encoders
        # that go together are chosen one after the other, so half a set is kept.
        wanted = component_inventory(
            path,
            family,
            shared.settings.default_settings,
            shared.path_manager,
            payload.overrides,
        )
        validate_inventory(
            {
                "rows": [
                    row
                    for row in wanted["rows"]
                    if payload.overrides.get(row["key"])
                    # Another slot's file that has gone since does not stop this one.
                    and payload.overrides[row["key"]] != before.get(row["key"])
                    and not row.get("incomplete")
                ]
            }
        )
        # update_choices returns new settings; it needs the file's path for its identity.
        updated = update_choices(
            shared.settings.default_settings, path, identity, payload.overrides
        )
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    shared.settings.default_settings[PROFILE_KEY] = updated[PROFILE_KEY]
    shared.settings.save_settings()
    choices, _ = session_choices(path, shared.settings.default_settings)
    inventory = component_inventory(
        path, family, shared.settings.default_settings, shared.path_manager
    )
    return {
        "saved": True,
        "choices": _slot_choices(choices, inventory["rows"]),
        "inventory": inventory,
    }


@router.post(
    "/checkpoints/{name:path}/components/download", dependencies=[Depends(require_owner_mode)]
)
def download_checkpoint_components(name: str):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models.component_profiles import component_inventory

    path, family = _checkpoint(name)
    inventory = component_inventory(
        path, family, shared.settings.default_settings, shared.path_manager
    )
    if shared.models.offline:
        raise HTTPException(400, "Offline mode: component downloads are disabled")
    from ruinedfooocus.core.preparation import PreparationRequest
    from ruinedfooocus.features.models import comfy_template_catalogue

    paths = shared.path_manager
    started = []
    for row in inventory.get("rows", []):
        if not row.get("download_available"):
            continue
        destination = Path(row["location"])
        if row.get("download_key"):
            request = paths.preparation_request(row["download_key"], destination=destination)
        elif row.get("template_item"):
            pinned = comfy_template_catalogue.resolve(row["template_item"])
            request = PreparationRequest(
                pinned["url"],
                destination,
                expected_size=pinned["bytes"],
                sha256=pinned["sha256"],
                model_root=destination.parent,
            )
        else:
            continue
        started.append(
            _enqueue_download(
                url=request.url,
                destination=destination,
                filename=destination.name,
                expected_size=request.expected_size,
                sha256=request.sha256,
                model_root=request.model_root,
            )
        )
    return {"started": started}


@router.post("/checkpoints/{name:path}/inspect", dependencies=[Depends(require_owner_mode)])
def inspect_checkpoint_weights(name: str):
    from ruinedfooocus.features.models.checkpoint_tools import (
        check_weights,
        format_report,
        inspect_checkpoint,
    )

    path, family = _checkpoint(name)
    report = inspect_checkpoint(path)
    checked = check_weights(path)
    return {
        "checkpoint": name,
        "family": family,
        "report": report,
        "checked": checked,
        "summary": format_report(report, family=family, checked=checked),
    }


@router.get("/checkpoints/{name:path}/quantize-plan", dependencies=[Depends(require_owner_mode)])
def get_checkpoint_quantize_plan(name: str):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import gpu_optimizer

    path = shared.models.get_file("checkpoints", name)
    if path is None:
        raise HTTPException(404, f"Checkpoint '{name}' is not installed.")
    try:
        return {"checkpoint": name, "plan": gpu_optimizer.plan(Path(path))}
    except Exception as error:
        return {"checkpoint": name, "plan": None, "reason": str(error)}


@router.post("/checkpoints/{name:path}/convert", dependencies=[Depends(require_owner_mode)])
def convert_checkpoint_weights(name: str, payload: CheckpointToolRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import gpu_optimizer
    from ruinedfooocus.features.models.checkpoint_tools import create_bf16_copy, create_fp16_copy

    from ruinedfooocus.core.model_cache import model_cache_file

    path = shared.models.get_file("checkpoints", name)
    if path is None:
        raise HTTPException(404, f"Checkpoint '{name}' is not installed.")
    path = Path(path)
    create = {
        "fp16": create_fp16_copy,
        "bf16": create_bf16_copy,
        "int8": gpu_optimizer.create_int8_copy,
        "fp8": gpu_optimizer.create_fp8_copy,
    }.get(payload.target_dtype.lower())
    if create is None:
        raise HTTPException(400, "target_dtype: choose fp16, bf16, int8 or fp8.")
    # The copy carries the source's record and preview, saved in the checkpoint cache.
    record = model_cache_file(shared.models, "checkpoints", path, source=path)
    try:
        info = json.loads(record.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = None
    preview = next(
        (
            candidate
            for candidate in map(record.with_suffix, (".jpeg", ".jpg", ".png", ".webp"))
            if candidate.is_file()
        ),
        None,
    )
    try:
        result = create(
            path,
            record.parent,  # A checkpoint in a subfolder keeps its record in one too.
            model_info=info if isinstance(info, dict) else None,
            preview=preview,
        )
    except Exception as error:
        raise HTTPException(400, str(error)) from error
    if not result.get("path"):
        raise HTTPException(400, result.get("message") or "No copy was created.")
    shared.models.update_all_models()
    output = Path(result["path"])
    return {"filename": output.name, "message": result.get("message")}


def _catalogue_entry_runnable(key, info):
    """False when the entry's ComfyUI class, or every family using it (VAEs and
    other parts), has no ComfyUI image workflow, such as SD 1.5."""
    from ruinedfooocus.features.models.image_components import ALIASES
    from ruinedfooocus.features.models.image_scope import without_template
    from ruinedfooocus.features.models.model_registry import load_registry

    try:
        registry = load_registry()
        annotation = registry.annotations_for(key, info)
        profile = registry.profile(annotation["profile_id"]) if annotation else {}
    except Exception:
        return True
    native = profile.get("native_class")
    if native:
        return not without_template(native)
    consumers = [ALIASES.get(name, name) for name in profile.get("consumers") or ()]
    return not consumers or not all(without_template(name) for name in consumers)


@router.get("/catalogue", dependencies=[Depends(require_owner_mode)])
def get_model_catalogue(
    category: str = Query("all"),
    q: str = Query(""),
):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.core.model_catalogue import load_catalogue
    from ruinedfooocus.features.chat import gguf_split
    from ruinedfooocus.features.chat.llama_models import local_models as local_chat_models
    from ruinedfooocus.features.models.catalogue_previews import template_preview
    from ruinedfooocus.integrations.media_paths import media_file_url

    entries, provenance = load_catalogue()
    query = q.strip().casefold()
    cache_root = configured_cache_root(shared.path_manager)

    installed_checkpoints = set(shared.models.get_names("checkpoints"))
    installed_loras = set(shared.models.get_names("loras"))
    installed_upscalers = set(shared.path_manager.upscaler_filenames)
    installed_chat = {Path(p).name for p in local_chat_models().values()}
    items = []
    for key, info in entries.items():
        path_key = info.get("path", "")
        # Chat models live in the llm and vision folders (not clip_vision).
        folder = path_key.replace("\\", "/").split("/")[0].lower()
        if key.startswith(("llm/", "vision/")) or folder in ("llm", "vision"):
            cat = "chat"
        elif "checkpoint" in path_key or "unet" in path_key:
            cat = "checkpoint"
        elif "lora" in path_key:
            cat = "lora"
        elif "upscaler" in path_key:
            cat = "upscaler"
        else:
            cat = "component"
        if category != "all" and cat != category:
            continue
        filename = info.get("filename", key)
        if gguf_split.is_later_part(filename):
            continue  # Listed, sized and downloaded with its first part.
        if query and query not in key.casefold() and query not in filename.casefold():
            continue
        if not _catalogue_entry_runnable(key, info):
            continue
        installed = (
            filename in installed_checkpoints
            or filename in installed_loras
            or filename in installed_upscalers
            or filename in installed_chat
        )
        preview = None
        if cat in ("checkpoint", "lora", "upscaler", "component"):
            try:
                tpl_img = template_preview(None, cache_root, filename=filename)
                if tpl_img and Path(tpl_img).is_file():
                    preview = media_file_url(tpl_img)
            except Exception:
                preview = None
        # "Qwen3-1.7B-Q8_0.gguf" -> name "Qwen3-1.7B", quantization "Q8_0".
        split = gguf_split.part(filename)
        stem = split[0] if split else Path(filename).stem
        sizes = [info.get("size")] + [
            (entries.get(p) or {}).get("size") for p in info.get("parts") or ()
        ]
        quant = re.search(r"(?i)[-_.](?:UD-)?((?:I?Q\d[\w]*|F16|F32|BF16|MXFP4))$", stem)
        items.append(
            {
                "key": key,
                "name": stem[: quant.start()] if quant else stem,
                "quant": quant.group(1).upper() if quant else "",
                "category": cat,
                "filename": filename,
                "path_key": path_key,
                "url": info.get("url"),
                "size_bytes": (
                    sum(sizes) if all(isinstance(size, int) for size in sizes) else None
                ),
                "sha256": info.get("sha256"),
                "source": provenance.get(key),
                "installed": installed,
                # Chat models have no pictures: the card shows an icon, not a stand-in.
                "preview_url": preview,
            }
        )
    return {"items": items, "total": len(items)}


_CLASSIFYING = set()


def _classify_in_background(entries, cache_dir, source, category):
    """Read listed files' headers once; the list refreshes when classes arrive."""
    from ruinedfooocus.features.models import popular_models

    key = (source, category)
    with _ARTWORK_LOCK:
        if key in _CLASSIFYING:
            return
        _CLASSIFYING.add(key)

    def run():
        try:
            if popular_models.classify_files(entries, cache_dir):
                ws_manager.broadcast_sync(
                    "models.artwork_updated", {"source": source, "category": category}
                )
        except Exception:
            pass
        finally:
            with _ARTWORK_LOCK:
                _CLASSIFYING.discard(key)

    threading.Thread(target=run, name="rf-civitai-classes", daemon=True).start()


_TASK_SIZES_ACTIVE = set()


def _gpu_vram_bytes():
    from ruinedfooocus.features.models import model_tasks

    return model_tasks.card_bytes()


@router.get("/tool-downloads", dependencies=[Depends(require_owner_mode)])
def get_tool_downloads():
    """Catalogue models each tool could use that are not on disk, with their size and
    estimated VRAM (Create's ControlNet, depth and style pickers, the Editor's tools)."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.image_processing.tool_downloads import tool_downloads

    return tool_downloads(
        shared.path_manager,
        configured_cache_root(shared.path_manager) / "popular",
        fetch=not shared.models.offline,
    )


@router.get("/tasks", dependencies=[Depends(require_owner_mode)])
def get_model_tasks(task: str = Query(""), q: str = Query(""), media: str = Query("")):
    """ComfyUI's image templates by task: files, sizes, VRAM estimate, options."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.features.models import comfy_template_catalogue, model_tasks
    from ruinedfooocus.integrations.media_paths import media_file_url

    from ruinedfooocus.backends.comfy import template_classes

    mappings = template_classes.load()
    cache_dir = configured_cache_root(shared.path_manager) / "popular"
    rows = model_tasks.items(
        task,
        shared.path_manager,
        cache_dir,
        options=comfy_templates.option_names,
        canvas=comfy_templates.template_canvas,
        kind=comfy_templates.safe_template_kind,
        media=media or None,
    )
    rows = [row for row in rows if comfy_templates.runs_here(row["template"])]
    words = q.casefold().split()
    if words:
        from ruinedfooocus.core.translation_manager import localize, request_locale

        def named(row):  # Also by its tasks, as the page names them.
            tasks = [
                text for name in row["tasks"] for text in (name, localize(name, request_locale()))
            ]
            names = (row["title"], row["family"], row["template"], *tasks)
            return "\n".join(map(str, names)).casefold()

        rows = [row for row in rows if (text := named(row)) and all(w in text for w in words)]
    entries = [row.pop("_entry") for row in rows]
    for entry, row in zip(entries, rows, strict=True):
        thumb = comfy_template_catalogue.thumbnail(row["template"])
        row["thumbnail_url"] = media_file_url(thumb) if thumb and thumb.is_file() else None
        aud = comfy_template_catalogue.audio_preview(row["template"]) if thumb is None else None
        row["audio_preview_url"] = media_file_url(aud) if aud and aud.is_file() else None
        template = row["template"]
        mapping = mappings.get(template) or {}
        kind = row["kind"]
        model_class = mapping.get("class")
        declared = mapping.get("file")
        diffusion_files = [f for f in row["files"] if f["folder"] in model_tasks.DIFFUSION_FOLDERS]
        primary = next((f for f in diffusion_files if f["name"] == declared), None)
        primary = primary or max(diffusion_files, key=lambda f: f["bytes"] or 0, default=None)
        edits = bool(primary) and bool(comfy_templates.name_variant(primary["name"]))
        if edits and comfy_templates.text_to_image(template):
            # Text to Material: another model draws, the edit model only finishes.
            drawing = (f for f in diffusion_files if not comfy_templates.name_variant(f["name"]))
            primary = next(drawing, primary)
            edits = False
        row["model"] = primary["name"] if primary else None
        can_create = bool(
            primary
            and model_class
            and any(
                item[0] == template for item in comfy_templates._class_workflows(model_class, kind)
            )
        )
        edit = comfy_templates.edit_inputs(template)
        editor_kind = None
        if edit:
            sources = [name for name in ("video", "audio", "model") if edit[f"{name}s"]]
            if len(sources) == 1 and edit["images"] <= 1:
                editor_kind = {"model": "3d"}.get(sources[0], sources[0])
            elif (
                not sources
                and edit["images"]
                and (
                    entry["category"] == "Image tool templates" or (can_create and kind == "image")
                )
            ):
                editor_kind = "image"
        row["can_create"] = can_create
        # Changes a given picture or video: it opens on Edit or Process, not Generate.
        row["edit_only"] = edits or bool(
            kind == "video" and edit and edit["videos"] and not edit["images"]
        )
        row["editor_kind"] = editor_kind
        row["about"] = comfy_templates.mesh_about(template) if kind == "3d" else []
        row["small"] = _small_version(row["template"])
    unknown = [entry for entry, row in zip(entries, rows, strict=True) if row["vram_bytes"] is None]
    key = task or "*"
    if unknown and not shared.models.offline and key not in _TASK_SIZES_ACTIVE:
        _TASK_SIZES_ACTIVE.add(key)

        def fill():
            try:
                if model_tasks.fetch_sizes(unknown, cache_dir):
                    ws_manager.broadcast_sync("models.artwork_updated", {"source": "tasks"})
            except Exception:
                pass
            finally:
                _TASK_SIZES_ACTIVE.discard(key)

        threading.Thread(target=fill, name="rf-template-sizes", daemon=True).start()
    return {
        "tasks": [
            {"name": name, "count": count}
            for name, count in model_tasks.tasks(media or None, comfy_templates.runs_here)
        ],
        "task": task,
        "items": rows,
        "gpu_vram_bytes": _gpu_vram_bytes(),
    }


@router.get("/music-styles", dependencies=[Depends(require_auth)])
def get_music_styles(checkpoint: str = Query(...), text: str = Query("", max_length=4000)):
    """The styles a music model knows, from what its makers publish, and which of a
    description's styles it hardly knows."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import music_styles

    return music_styles.advice(checkpoint, text, offline=bool(shared.models.offline))


class TaskDownloadRequest(BaseModel):
    template: str


@router.get("/companions", dependencies=[Depends(require_owner_mode)])
def model_companions(checkpoint: str = Query(""), base: str = Query("")):
    """The files a model's workflow still needs (they download with it): for an
    installed model by name, or, before a Civitai download, by its base model."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation.comfy_templates import companion_files

    if base and not checkpoint:
        return _companions_for_base(base)
    path = shared.models.get_file("checkpoints", checkpoint)
    if path is None:
        raise HTTPException(404, "Model not found.")
    files = companion_files(path, shared.path_manager)
    return {
        "checkpoint": checkpoint,
        "missing": [
            {"name": item["name"], "folder": item.get("folder"), "bytes": item.get("bytes")}
            for item in files
        ],
    }


def _companions_for_base(base):
    """Parts the workflow of a model of this Civitai base loads, not installed, with
    sizes: a checkpoint may carry them inside (then they are skipped after download)."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.models import comfy_template_catalogue, model_tasks
    from ruinedfooocus.features.models.popular_models import supported_family

    family = supported_family(base)
    template = _plain_template(family) if family else None
    if template is None:
        return {"base": base, "family": family, "missing": [], "bytes": 0}
    cache_dir = configured_cache_root(shared.path_manager) / "popular"
    sizes = model_tasks.known_sizes(cache_dir)
    own = str(template_classes.load().get(template, {}).get("file") or "")
    loaded = set(_loaded_template_files(template))
    missing, unknown = [], []
    for item in comfy_template_catalogue.required_files(template) or []:
        if (
            item["name"] == own
            or item["folder"] in model_tasks.DIFFUSION_FOLDERS
            or (loaded and item["name"] not in loaded)
            or comfy_template_catalogue.installed_file(item, shared.path_manager) is not None
        ):
            continue
        size = sizes.get(item.get("url"))
        if size is None:
            unknown.append(item)
        missing.append({"name": item["name"], "folder": item["folder"], "bytes": size})
    if unknown and not shared.models.offline:
        threading.Thread(
            target=model_tasks.fetch_sizes,
            args=([{"files": unknown}], cache_dir),
            name="rf-companion-sizes",
            daemon=True,
        ).start()
    return {
        "base": base,
        "family": family,
        "missing": missing,
        "bytes": None if unknown else sum(row["bytes"] for row in missing),
    }


def _plain_template(family):
    """The class's plainest workflow: one that starts from a prompt (no input image)
    and loads the fewest other files, as a fresh Generate with the model would."""
    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.features.models import comfy_template_catalogue

    def rank(template):
        try:
            images = len(comfy_templates.image_loaders(template))
        except Exception:
            images = 9
        files = len(comfy_template_catalogue.required_files(template) or [])
        return (images > 0, files)

    templates = list(template_classes.templates_for(family))
    return min(templates, key=rank) if templates else None


def _loaded_template_files(template):
    from ruinedfooocus.features.generation import comfy_templates

    try:
        return comfy_templates._loaded_files(template) or ()
    except Exception:
        return ()


@router.post("/tasks/download", dependencies=[Depends(require_owner_mode)])
def download_task_template(payload: TaskDownloadRequest):
    """Queue every missing file of one ComfyUI template (hash-checked, shared)."""
    entry = _template_entry(payload.template)
    if entry is None:
        raise HTTPException(404, "No such ComfyUI template.")
    return download_popular_model(PopularDownloadRequest(source="ComfyUI", entry=entry))


class StarterDownloadRequest(BaseModel):
    purpose: str
    small: bool = False


def _starter(purpose, small=False):
    """(starter, all its files, those it still needs) of one purpose; 404 for an unknown one."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.image_editing import edit_tasks
    from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

    starter = edit_tasks.STARTERS.get(purpose)
    if starter is None:
        raise HTTPException(404, "No such model.")
    if small and "small" not in starter:
        raise HTTPException(404, "This model has no smaller version.")
    files = edit_tasks.starter_files(
        purpose, catalogue.required_files(starter["template"]) or [], small
    )
    manager = shared.path_manager
    return starter, files, [item for item in files if not catalogue.installed_file(item, manager)]


def _small_version(template):
    """The smaller files of a first model that runs this template: what to ask for, their
    download and memory. None without such files."""
    from ruinedfooocus.features.image_editing.edit_tasks import STARTERS
    from ruinedfooocus.features.models import model_tasks

    for purpose, starter in STARTERS.items():
        if starter["template"] == template and "small" in starter:
            _, files, missing = _starter(purpose, small=True)
            return {
                "purpose": purpose,
                "model": files[0]["name"],
                "missing_bytes": sum(item["bytes"] for item in missing),
                "vram_bytes": model_tasks.vram_estimate(files),
            }
    return None


@router.get("/starters", dependencies=[Depends(require_owner_mode)])
def list_starters():
    """A first model for each purpose of the Generate page: what it downloads, how large it
    is, whether the card holds it, and its licence. Nothing is downloaded here."""
    import shutil

    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.image_editing.edit_tasks import STARTERS
    from ruinedfooocus.features.models import model_tasks

    card, items = _gpu_vram_bytes(), {}

    def version(purpose, small):
        starter, files, missing = _starter(purpose, small)
        need = model_tasks.vram_estimate(files)
        return starter, {
            "model": files[0]["name"] if files else next(iter(starter["files"])),
            "files": [{"name": item["name"], "bytes": item["bytes"]} for item in missing],
            "bytes": sum(item["bytes"] for item in missing),
            "vram_bytes": need,
            "fits": None if not card else need <= card * 0.95,
        }

    for purpose in STARTERS:
        starter, full = version(purpose, False)
        items[purpose] = {
            "name": starter["name"],
            **full,
            "small": version(purpose, True)[1] if "small" in starter else None,
            "license": starter["license"],
            "license_url": starter["license_url"],
        }
    try:
        folder = Path(shared.path_manager.get_model_folders("checkpoints")[0])
        while not folder.exists() and folder != folder.parent:
            folder = folder.parent
        free = shutil.disk_usage(folder).free
    except (OSError, IndexError, KeyError):
        free = None
    return {"items": items, "free_disk": free, "offline": bool(shared.models.offline)}


@router.post("/starters/download", dependencies=[Depends(require_owner_mode)])
def download_starter(payload: StarterDownloadRequest):
    """Queue the files a starter still needs; the user saw their size and licence."""
    import ruinedfooocus.app.state as shared

    *_, missing = _starter(payload.purpose, payload.small)
    if shared.models.offline:
        raise HTTPException(409, "RuinedFooocus is offline. Go online to download a model.")
    started = [_queue_template_file(item, shared.path_manager) for item in missing]
    return {"started": [item["name"] for item in missing], "count": len(started)}


def _template_entry(template):
    from ruinedfooocus.features.models import comfy_template_catalogue

    return next(
        (
            entry
            for category in comfy_template_catalogue.CATEGORIES
            for entry in comfy_template_catalogue.entries(category=category)
            if entry["template"] == template
        ),
        None,
    )


def _queue_template_file(file, manager):
    from ruinedfooocus.features.models import comfy_template_catalogue

    resolved = comfy_template_catalogue.resolve(file)
    try:
        destination = manager.download_destination(
            resolved["folder"], resolved["name"], media=resolved.get("media")
        )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    return _enqueue_download(
        url=resolved["url"],
        destination=Path(destination).expanduser().resolve(),
        filename=resolved["name"],
        expected_size=resolved.get("bytes"),
        sha256=resolved.get("sha256"),
    )


@router.get("/popular", dependencies=[Depends(require_owner_mode)])
def get_popular_models(
    source: str = Query("ComfyUI"),
    category: str = Query(""),
    sort: str = Query(""),
    period: str = Query("This month"),
    include_mature: bool = Query(False),
    q: str = Query(""),
    base: str = Query("", description="A ComfyUI model class: only what is made for it"),
    media: str = Query("images", description="images or video (Civitai)"),
):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.models import comfy_template_catalogue, popular_models
    from ruinedfooocus.features.models.model_media import class_media
    from ruinedfooocus.integrations.media_paths import media_file_url

    if source not in popular_models.SOURCES:
        raise HTTPException(400, f"Choose one of {popular_models.SOURCES}")
    categories = {name: list(values) for name, values in popular_models.CATEGORIES.items()}
    if media == "video":  # Civitai has next to nothing else for video models.
        categories["Civitai"] = categories["Civitai"][:2]
    cat = category or categories[source][0]
    query = q.strip()
    searched = bool(query) and source == "Civitai" and not shared.models.offline
    sort_name = sort or next(iter(popular_models.SORTS[source]))
    cache_dir = configured_cache_root(shared.path_manager) / "popular"

    if source == "ComfyUI":
        raw_items = comfy_template_catalogue.entries(category=cat, sort=sort_name)
        status = "ComfyUI official templates"
    else:
        try:
            loaded = popular_models.load(
                source,
                cat,
                sort_name,
                period,
                cache_dir=cache_dir,
                include_mature=include_mature,
                # The Video tab asks Civitai for video base models, not its overall top.
                base=base or ("media:video" if media == "video" else None),
                text=query if searched else "",
            )
            raw_items = loaded.get("entries") or []
            status = loaded.get("error") or (
                f"Updated {loaded['fetched']}" if loaded.get("fetched") else ""
            )
            if source == "Civitai":
                listed = raw_items
                if media == "video":
                    # Video models and their LoRAs: the class ComfyUI's video
                    # templates run.
                    raw_items = [e for e in listed if class_media(e.get("family")) == "video"]
                else:
                    # Each file's ComfyUI class (read from its header) replaces the label.
                    raw_items, hidden = popular_models.apply_file_classes(listed, cache_dir)
                    raw_items = [e for e in raw_items if class_media(e.get("family")) != "video"]
                    if hidden:
                        status += f" · {hidden} hidden (no ComfyUI image workflow)"
                if not shared.models.offline:
                    _classify_in_background(listed, cache_dir, source, cat)
        except Exception as error:
            raw_items, status = [], str(error)

    query = "" if searched else query.casefold()  # The site has found them by the words.
    items = []
    for item in raw_items:
        title = str(item.get("title") or item.get("name") or item.get("filename") or "")
        if (
            query
            and query not in title.casefold()
            and query not in str(item.get("family", "")).casefold()
        ):
            continue
        thumb = None
        if source == "ComfyUI":
            tpl_id = item.get("template") or item.get("name", "")
            tpath = comfy_template_catalogue.thumbnail(tpl_id)
            if tpath and tpath.is_file():
                thumb = media_file_url(tpath)
        else:
            # No stand-in picture of another model: the card shows an icon instead.
            tpath = popular_models.thumbnail_path(item, cache_dir)
            if tpath is not None and tpath.is_file():
                thumb = media_file_url(tpath)
        is_inst = False
        if source == "ComfyUI":
            is_inst = bool(comfy_template_catalogue.is_installed(item, shared.path_manager))
        else:
            p = popular_models.installed_path(item, shared.path_manager)
            is_inst = bool(p is not None and p.is_file())
        items.append(
            {
                **item,
                "preview_url": thumb,
                "installed": is_inst,
            }
        )

    if source != "ComfyUI" and raw_items and not shared.models.offline:
        missing_art = [
            it
            for it in raw_items[:100]
            # An entry without a picture has nothing to fetch.
            if (art := popular_models.thumbnail_path(it, cache_dir)) is not None
            and not art.is_file()
        ]
        if missing_art:
            art_key = (source, cat, sort_name, period)
            with _ARTWORK_LOCK:
                if art_key not in _ARTWORK_ACTIVE:
                    _ARTWORK_ACTIVE.add(art_key)

                    def fetch_art():
                        try:
                            arrived = popular_models.fetch_artwork(missing_art, cache_dir)
                            if arrived > 0:
                                ws_manager.broadcast_sync(
                                    "models.artwork_updated",
                                    {"source": source, "category": cat, "count": arrived},
                                )
                        except Exception:
                            pass
                        finally:
                            with _ARTWORK_LOCK:
                                _ARTWORK_ACTIVE.discard(art_key)

                    threading.Thread(
                        target=fetch_art, name="rf-popular-artwork", daemon=True
                    ).start()

    return {
        "source": source,
        "category": cat,
        "sort": sort_name,
        "status": status,
        "sources": list(popular_models.SOURCES),
        "categories": categories,
        "made_for": _made_for(media, cache_dir) if source == "Civitai" else [],
        "sorts": {k: list(v.keys()) for k, v in popular_models.SORTS.items()},
        "periods": list(popular_models.PERIODS.keys()),
        "items": items[:100],
    }


def _made_for(media, cache_dir):
    """The installed models' classes that Civitai lists something for."""
    from ruinedfooocus.features.models import popular_models

    listed = set(popular_models.listed_classes(cache_dir))
    items = installed_items("checkpoints", "", "video" if media == "video" else "images")
    return sorted({item["family"] for item in items if item["family"] in listed})


@router.post("/popular/download", dependencies=[Depends(require_owner_mode)])
def download_popular_model(payload: PopularDownloadRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import comfy_template_catalogue, popular_models

    _require_online()
    if payload.source == "ComfyUI":
        missing = comfy_template_catalogue.missing_files(payload.entry, shared.path_manager)
        if not missing:
            return {"started": []}
        return {"started": [_queue_template_file(file, shared.path_manager) for file in missing]}

    import requests

    try:
        resolved = popular_models.resolve_file(payload.entry)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except requests.RequestException as error:
        raise HTTPException(502, f"{payload.source} did not answer. Try again later.") from error
    dest = popular_models.installed_path(resolved, shared.path_manager)
    if dest is None:
        raise HTTPException(400, "No destination model folder configured.")
    dl_id = _enqueue_download(
        url=resolved["url"],
        destination=dest,
        filename=dest.name,
        expected_size=popular_models.verification_size(resolved | {"source": payload.source}),
        sha256=resolved.get("sha256"),
    )
    with _DOWNLOADS_LOCK:
        return {"download": _DOWNLOADS[dl_id], "started": [dl_id]}


def _start_download_subscription(dl_id: str, spec: dict):
    from concurrent.futures import CancelledError
    from ruinedfooocus.core.preparation import PreparationRequest, preparation_service

    url = spec["url"]
    destination = spec["destination"]
    filename = spec["filename"]
    expected_size = spec["expected_size"]
    sha256 = spec["sha256"]
    model_root = spec["model_root"]

    sub_box: list[object | None] = [None]

    def on_progress(received, total, bps):
        broadcast_payload = None
        with _DOWNLOADS_LOCK:
            rec = _DOWNLOADS.get(dl_id)
            if rec is None or rec["status"] != "downloading":
                return
            current_sub = sub_box[0]
            if current_sub is not None and _DOWNLOAD_HANDLES.get(dl_id) is not current_sub:
                return
            rec["queued"] = False
            if received == 0:
                received = rec["received_bytes"]
            effective_total = total or rec["total_bytes"] or 0
            pct = float(received) / float(effective_total) if effective_total else 0.0
            rec["received_bytes"] = received
            rec["total_bytes"] = effective_total
            rec["bytes_per_sec"] = bps
            rec["progress"] = pct
            broadcast_payload = {
                "id": dl_id,
                "filename": filename,
                "destination": str(destination),
                "received_bytes": received,
                "queued": False,
                "total_bytes": effective_total,
                "bytes_per_sec": bps,
                "progress": pct,
            }
        if broadcast_payload is not None:
            ws_manager.broadcast_sync("download.progress", broadcast_payload)

    preparation_service.wait_until_clear(destination, timeout=2.0)
    req = PreparationRequest(
        url,
        destination,
        expected_size=expected_size,
        sha256=sha256,
        model_root=model_root or destination.parent,
    )
    sub = preparation_service.submit(req, progress=on_progress)
    with _DOWNLOADS_LOCK:
        record = _DOWNLOADS[dl_id]
        active = record["status"] == "downloading"
        if active:
            sub_box[0] = sub
            _DOWNLOAD_HANDLES[dl_id] = sub
        if active and record.get("queued"):
            ws_manager.broadcast_sync(
                "download.queued",
                {
                    "id": dl_id,
                    "filename": filename,
                    "destination": str(destination),
                    "received_bytes": record["received_bytes"],
                    "total_bytes": record["total_bytes"],
                    "bytes_per_sec": 0,
                    "progress": record["progress"],
                    **({"parents": list(record["parents"])} if "parents" in record else {}),
                },
            )
    if not active:
        sub.cancel()
        return

    def watch():
        try:
            sub.result()
        except Exception as error:
            with _DOWNLOADS_LOCK:
                active = _DOWNLOAD_HANDLES.get(dl_id)
                if active not in (None, sub):
                    return
                if active is sub:
                    _DOWNLOAD_HANDLES.pop(dl_id, None)
                rec = _DOWNLOADS.get(dl_id)
                is_paused = dl_id in _PAUSING_IDS or (rec is not None and rec["status"] == "paused")
                if is_paused:
                    _PAUSING_IDS.discard(dl_id)
                    if rec is not None:
                        rec["status"] = "paused"
                        rec["bytes_per_sec"] = 0.0
                    return
                _DOWNLOAD_SPECS.pop(dl_id, None)
                is_cancelled = isinstance(error, CancelledError) or "Cancel" in type(error).__name__
                status = "cancelled" if is_cancelled else "failed"
                if status == "failed":
                    _RETRY_SPECS[dl_id] = spec
                err_text = None if status == "cancelled" else str(error)
                if rec is not None:
                    rec["status"] = status
                    rec["bytes_per_sec"] = 0.0
                    rec["error"] = err_text
            ws_manager.broadcast_sync(
                f"download.{status}",
                {
                    "id": dl_id,
                    "filename": filename,
                    "destination": str(destination),
                    "error": err_text,
                },
            )
            return

        with _DOWNLOADS_LOCK:
            if _DOWNLOAD_HANDLES.get(dl_id) is not sub:
                return
            _DOWNLOAD_HANDLES.pop(dl_id, None)
            _DOWNLOAD_SPECS.pop(dl_id, None)
            _PAUSING_IDS.discard(dl_id)
            rec = _DOWNLOADS.get(dl_id)
            if rec is not None:
                if rec["total_bytes"]:
                    rec["received_bytes"] = rec["total_bytes"]
                rec["status"] = "completed"
                rec["progress"] = 1.0
                rec["bytes_per_sec"] = 0.0
                rec["error"] = None

        import ruinedfooocus.app.state as shared

        try:
            shared.path_manager.refresh_upscalers()
        except Exception:
            _LOG.warning("Could not refresh upscalers after a completed download", exc_info=True)
        try:
            shared.models.update_all_models()
        except Exception:
            _LOG.warning(
                "Could not refresh model catalogues after a completed download", exc_info=True
            )
        ws_manager.broadcast_sync(
            "download.completed",
            {"id": dl_id, "filename": filename, "destination": str(destination)},
        )
        try:
            _queue_companions(destination)
        except Exception:
            _LOG.warning("Could not queue the parts %s loads", destination.name, exc_info=True)

    threading.Thread(target=watch, name=f"rf-dl-{dl_id}", daemon=True).start()


# Folders whose files are models a workflow runs (the rest are its parts).
_MODEL_FOLDERS = frozenset({"checkpoints", "diffusion_models", "unet"})


def _queue_companions(destination):
    """Queue the parts a downloaded model's workflow loads (text encoder, VAE...), so
    a model from Civitai, Hugging Face or a URL is ready to use when its download ends.
    Template downloads list their parts already: queueing a part twice joins the
    running download."""
    import ruinedfooocus.app.state as shared

    path = Path(destination)
    if shared.models.offline or not _MODEL_FOLDERS.intersection(p.lower() for p in path.parts):
        return []
    from ruinedfooocus.features.generation.comfy_templates import companion_files

    started, failed = [], []
    try:
        items = companion_files(path, shared.path_manager)
    except Exception as error:
        _LOG.warning("Could not list the files %s needs", path.name, exc_info=True)
        items, failed = [], [str(error)]
    for item in items:
        try:
            started.append(_queue_template_file(item, shared.path_manager))
        except Exception as error:
            _LOG.warning("Could not queue %s for %s", item.get("name"), path.name, exc_info=True)
            detail = error.detail if isinstance(error, HTTPException) else error
            failed.append(f"{item.get('name')}: {detail}")
    if started:
        _LOG.info("Queued %d file(s) the workflow of %s loads", len(started), path.name)
    if failed:
        # The model is on disk but cannot run yet: say so where downloads are
        # followed, with Retry (which queues whatever is still missing).
        _record_failure(
            f"Files {path.name} needs",
            str(path),
            "Could not queue: " + "; ".join(failed),
            companions_for=str(path),
        )
    return started


def _record_failure(label, destination, error, **extra):
    """A failed entry in Downloads for work that never became a transfer."""
    dl_id = uuid.uuid4().hex[:12]
    record = dict(
        id=dl_id,
        filename=label,
        destination=destination,
        url="",
        status="failed",
        queued=False,
        received_bytes=0,
        total_bytes=0,
        bytes_per_sec=0.0,
        progress=0.0,
        error=error,
        started_at=time.time(),
        **extra,
    )
    with _DOWNLOADS_LOCK:
        _DOWNLOADS[dl_id] = record
    ws_manager.broadcast_sync("download.failed", dict(record))
    return dl_id


def _enqueue_download(
    *,
    url: str,
    destination: Path,
    filename: str,
    expected_size=None,
    sha256=None,
    model_root=None,
    parent=None,
):
    """Queue a file (or join its running download). ``parent``: the download this file
    is a part of (a split GGUF's other parts, a vision model's projector); stopping
    every parent that needs it stops it too. A file asked for on its own has none."""
    from urllib.parse import urlsplit

    from ruinedfooocus.core.cache_contract import canonical_path_key

    parsed = urlsplit(url)
    path_parts = parsed.path.split("/")
    if parsed.hostname == "huggingface.co" and len(path_parts) >= 6 and path_parts[3] == "blob":
        # The file page serves HTML. Keep the exact repository, revision and filename.
        path_parts[3] = "resolve"
        url = parsed._replace(path="/".join(path_parts), fragment="").geturl()
    destination = Path(destination).resolve()
    # First, or the saver writes over what an earlier run left unfinished.
    restore_interrupted_downloads()
    dl_id = uuid.uuid4().hex[:12]
    spec = {
        "url": url,
        "destination": destination,
        "filename": filename,
        "expected_size": expected_size,
        "sha256": sha256,
        "model_root": model_root,
    }
    record = {
        "id": dl_id,
        "filename": filename,
        "destination": str(destination),
        "url": url,
        "status": "downloading",
        "queued": True,
        "received_bytes": 0,
        "total_bytes": expected_size or 0,
        "bytes_per_sec": 0.0,
        "progress": 0.0,
        "error": None,
        "started_at": time.time(),
    }
    if parent:
        record["parents"] = [parent]
    resume_id = None
    with _DOWNLOADS_LOCK:
        for existing_id, active in _DOWNLOAD_SPECS.items():
            if canonical_path_key(active["destination"]) != canonical_path_key(destination):
                continue
            existing = _DOWNLOADS[existing_id]
            if (active["url"] != url and not (sha256 and sha256 == active["sha256"])) or (
                sha256 and active["sha256"] and sha256 != active["sha256"]
            ):
                raise HTTPException(409, "A different file is already queued for this destination.")
            if existing["status"] in ("downloading", "paused"):
                _join_parent(existing, parent)
            if existing["status"] == "downloading":
                return existing_id
            if existing["status"] == "paused":
                resume_id = existing_id
                break
        if resume_id is None:
            _DOWNLOADS[dl_id] = record
            _DOWNLOAD_SPECS[dl_id] = spec
    if resume_id is not None:
        resume_download(resume_id)
        return resume_id
    try:
        _start_download_subscription(dl_id, spec)
    except Exception:
        with _DOWNLOADS_LOCK:
            _DOWNLOADS.pop(dl_id, None)
            _DOWNLOAD_SPECS.pop(dl_id, None)
            _DOWNLOAD_HANDLES.pop(dl_id, None)
        raise
    return dl_id


def _require_online():
    """Offline mode makes no connections: every way to start a transfer checks it."""
    import ruinedfooocus.app.state as shared

    if getattr(getattr(shared, "models", None), "offline", False):
        raise HTTPException(409, "Offline mode: downloads need a connection.")


def _join_parent(record, parent):
    """A file asked for again: on its own it no longer stops with any parent."""
    if parent is None:
        record.pop("parents", None)
    elif "parents" in record and parent not in record["parents"]:
        record["parents"].append(parent)


def _cancel_parts(parent_id):
    """Stop the parts queued with a stopped download that no other download needs.
    Every owner but a stopped one keeps a part: a running, paused, failed (it can be
    retried) or finished model still loads it."""
    orphans = []
    with _DOWNLOADS_LOCK:
        for part_id, record in _DOWNLOADS.items():
            parents = record.get("parents")
            if not parents or parent_id not in parents:
                continue
            parents.remove(parent_id)
            if not parents and record["status"] in ("downloading", "paused"):
                orphans.append(part_id)  # "parents" == []: nobody needs it now.
    for part_id in orphans:
        try:
            # Checked again under the lock: an owner or a request of its own may
            # have joined since.
            _stop_download(part_id, orphan_only=True)
        except HTTPException:  # It finished or stopped meanwhile.
            pass


@router.get("/downloads", dependencies=[Depends(require_owner_mode)])
def list_downloads():
    restore_interrupted_downloads()
    with _DOWNLOADS_LOCK:
        return {"downloads": [dict(record) for record in reversed(_DOWNLOADS.values())]}


@router.post("/downloads", dependencies=[Depends(require_owner_mode)])
def start_download(payload: DownloadStartRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.model_catalogue import load_catalogue

    _require_online()
    url = payload.url
    path_key = payload.path_key
    filename = payload.filename
    expected_size = None
    sha256 = payload.sha256
    media = payload.media
    part_keys = ()
    projector = None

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
        part_keys = entry.get("parts") or ()
        # A vision chat model sees pictures through its projector: it comes along.
        if entry.get("mmproj") and ("vision/" + entry["mmproj"]) in entries:
            projector = "vision/" + entry["mmproj"]
    elif url:
        from ruinedfooocus.features.models import popular_models
        from ruinedfooocus.features.models.model_media import family_media_or_none
        import requests

        try:
            civitai = popular_models.resolve_civitai_download(url)
        except (ValueError, requests.HTTPError) as error:
            raise HTTPException(400, str(error)) from error
        except requests.RequestException as error:
            raise HTTPException(502, "Could not reach Civitai to resolve this model.") from error
        if civitai:
            url = civitai["url"]
            filename = filename or civitai["filename"]
            sha256 = civitai["sha256"]
            path_key = civitai["folder"] or path_key
            media = family_media_or_none(civitai.get("base")) or media
        from ruinedfooocus.core.preparation import validate_public_download_url

        try:
            validate_public_download_url(url)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    if not url or not filename:
        raise HTTPException(400, "Provide a catalogue key or url + filename.")
    if Path(filename).name != filename or ".." in filename:
        raise HTTPException(400, "Invalid download filename.")

    if path_key == "workflows":
        from ruinedfooocus.core.paths import data_path

        if Path(filename).suffix.lower() not in {".json", ".zip"}:
            raise HTTPException(400, "Workflow downloads must be JSON files or ZIP archives.")
        dest_root = data_path("workflows")
        media = None
    else:
        dest_root = shared.path_manager.model_paths.get(path_key)
    if isinstance(dest_root, list) and dest_root:
        dest_root = dest_root[0]
    if dest_root is None or media:
        # A model type goes to the media folder of the Models tab it was asked from.
        folder_name = path_key.removeprefix("path_")
        try:
            dest_root = shared.path_manager.download_destination(
                folder_name, filename, media=media
            ).parent
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except Exception:
            pass
    if dest_root is None:
        raise HTTPException(400, f"Unknown model path key: {path_key}")
    dest = Path(dest_root).expanduser().resolve() / filename

    with _DOWNLOADS_LOCK:
        running = {
            key for key, rec in _DOWNLOADS.items() if rec["status"] in ("downloading", "paused")
        }
    dl_id = None
    try:
        dl_id = _enqueue_download(
            url=url,
            destination=dest,
            filename=filename,
            expected_size=expected_size,
            sha256=sha256,
        )
        # A split GGUF's other parts go to the same folder (llama.cpp needs them there).
        for part_key in part_keys:
            part = entries.get(part_key)
            if part is None:
                raise ValueError(f"Catalogue part '{part_key}' not found.")
            if not (dest.parent / part["filename"]).is_file():
                _enqueue_download(
                    url=part["url"],
                    destination=dest.parent / part["filename"],
                    filename=part["filename"],
                    expected_size=part.get("size"),
                    sha256=part.get("sha256"),
                    parent=dl_id,
                )
        if projector is not None:
            name = entries[projector]["filename"]
            folders = shared.path_manager.get_model_folders("vision")
            if not any((Path(folder) / name).is_file() for folder in folders):
                # Where and how RF fetches it on first use: pinned URL, size, checksum.
                request = shared.path_manager.preparation_request(projector)
                _enqueue_download(
                    url=request.url,
                    destination=request.destination,
                    filename=name,
                    expected_size=request.expected_size,
                    sha256=request.sha256,
                    parent=dl_id,
                )
    except Exception as error:
        # A part that cannot be queued leaves no model without it: a download this
        # request started stops, with the parts already queued for it.
        if dl_id is not None and dl_id not in running:
            try:
                _stop_download(dl_id)
            except HTTPException:
                pass
        if isinstance(error, HTTPException):
            raise
        raise HTTPException(400, str(error)) from error
    with _DOWNLOADS_LOCK:
        return {"download": _DOWNLOADS[dl_id]}


@router.post("/downloads/{download_id}/pause", dependencies=[Depends(require_owner_mode)])
def pause_download(download_id: str):
    handle = None
    rec_copy = None
    with _DOWNLOADS_LOCK:
        rec = _DOWNLOADS.get(download_id)
        if rec is None:
            raise HTTPException(404, "Download not found.")
        if rec.get("can_pause") is False:
            raise HTTPException(409, "This package download can be stopped but not paused.")
        if rec["status"] == "paused":
            return {"download": dict(rec)}
        if rec["status"] != "downloading":
            raise HTTPException(409, "Download is not active.")
        _PAUSING_IDS.add(download_id)
        rec["status"] = "paused"
        rec["bytes_per_sec"] = 0.0
        handle = _DOWNLOAD_HANDLES.pop(download_id, None)
        rec_copy = dict(rec)
    if handle is not None:
        handle.cancel()
    ws_manager.broadcast_sync("download.paused", rec_copy)
    return {"download": rec_copy}


@router.post("/downloads/{download_id}/resume", dependencies=[Depends(require_owner_mode)])
def resume_download(download_id: str):
    with _DOWNLOADS_LOCK:
        rec = _DOWNLOADS.get(download_id)
        if rec is None:
            raise HTTPException(404, "Download not found.")
        if rec["status"] == "paused":
            _require_online()
        if rec["status"] == "downloading":
            return {"download": dict(rec)}
        if rec["status"] != "paused":
            raise HTTPException(409, "Download is not paused.")
        spec = _DOWNLOAD_SPECS.get(download_id)
        if spec is None:
            raise HTTPException(409, "Download cannot be resumed.")
        _PAUSING_IDS.discard(download_id)
        rec["status"] = "downloading"
        rec["interrupted"] = False
        rec["queued"] = True
        rec["bytes_per_sec"] = 0.0
        rec["error"] = None
    try:
        _start_download_subscription(download_id, spec)
    except Exception as error:
        with _DOWNLOADS_LOCK:
            rec = _DOWNLOADS.get(download_id)
            if rec is not None:
                rec["status"] = "paused"
                rec["bytes_per_sec"] = 0.0
        raise HTTPException(
            409, "Download is still pausing; please try resuming again in a second."
        ) from error
    with _DOWNLOADS_LOCK:
        return {"download": dict(_DOWNLOADS[download_id])}


@router.post("/downloads/{download_id}/retry", dependencies=[Depends(require_owner_mode)])
def retry_download(download_id: str):
    """Fetch a failed download again as the same entry (a part keeps its owners)."""
    from ruinedfooocus.core.cache_contract import canonical_path_key

    with _DOWNLOADS_LOCK:
        rec = _DOWNLOADS.get(download_id)
        if rec is None:
            raise HTTPException(404, "Download not found.")
        if rec["status"] in ("downloading", "paused"):
            return {"download": dict(rec)}
        _require_online()
        if rec["status"] != "failed":
            raise HTTPException(409, "Only a failed download can be retried.")
        companions = rec.get("companions_for")
        spec = _RETRY_SPECS.get(download_id)
        if companions is None and spec is None:
            raise HTTPException(
                409, "This download cannot be retried here; start it again where you chose it."
            )
        if spec is not None:
            key = canonical_path_key(spec["destination"])
            if any(
                canonical_path_key(other["destination"]) == key
                for other in _DOWNLOAD_SPECS.values()
            ):
                raise HTTPException(409, "This file is already downloading.")
            _RETRY_SPECS.pop(download_id, None)
            _DOWNLOAD_SPECS[download_id] = spec
            rec.update(status="downloading", queued=True, error=None, bytes_per_sec=0.0)
        else:
            _DOWNLOADS.pop(download_id)  # The files it queues get entries of their own.
    if companions is not None:
        return {"started": _queue_companions(Path(companions)), "download": None}
    try:
        _start_download_subscription(download_id, spec)
    except Exception as error:
        with _DOWNLOADS_LOCK:
            _DOWNLOAD_SPECS.pop(download_id, None)
            _RETRY_SPECS[download_id] = spec
            rec.update(status="failed", queued=False, error=str(error))
        raise HTTPException(409, str(error)) from error
    with _DOWNLOADS_LOCK:
        return {"download": dict(_DOWNLOADS[download_id])}


@router.delete("/downloads/{download_id}", dependencies=[Depends(require_owner_mode)])
def cancel_download(download_id: str):
    return _stop_download(download_id)


def _stop_download(download_id, *, orphan_only=False):
    cancelled_payload = None
    with _DOWNLOADS_LOCK:
        managed = _MANAGED_CANCEL.get(download_id)
        handle = _DOWNLOAD_HANDLES.get(download_id)
        rec = _DOWNLOADS.get(download_id)
        if rec is None:
            raise HTTPException(404, "Download not found.")
        if rec["status"] not in ("paused", "downloading"):
            raise HTTPException(409, "Download is no longer active.")
        if orphan_only and rec.get("parents") != []:
            return {"cancelled": False, "id": download_id}
        if managed is not None:
            if not managed():
                raise HTTPException(409, "Download has finished.")
            return {"cancelled": True, "id": download_id}
        partial = (rec.get("url"), Path(rec["destination"]))
        _PAUSING_IDS.discard(download_id)
        _DOWNLOAD_SPECS.pop(download_id, None)
        if handle is None:
            rec["status"] = "cancelled"
            rec["bytes_per_sec"] = 0.0
            rec["error"] = None
            cancelled_payload = {
                "id": download_id,
                "filename": rec["filename"],
                "destination": rec["destination"],
                "error": None,
            }
    if handle is not None:
        handle.cancel()
    elif cancelled_payload is not None:
        ws_manager.broadcast_sync("download.cancelled", cancelled_payload)
    if partial[0]:
        # Stop discards what was downloaded (Pause keeps it): once the job lets go.
        from ruinedfooocus.core.preparation import preparation_service

        threading.Thread(
            target=preparation_service.discard_partial,
            args=partial,
            name=f"rf-dl-discard-{download_id}",
            daemon=True,
        ).start()
    _cancel_parts(download_id)
    return {"cancelled": True, "id": download_id}


def _family_of(path):
    import ruinedfooocus.app.state as shared

    for kind in ("checkpoints", "loras"):
        meta = shared.models.get_models_by_path(kind, Path(path), fetch=False)
        if meta:
            return shared.models.get_model_base(meta)
    return None


@router.get("/media-sort", dependencies=[Depends(require_owner_mode)])
def media_sort_plan():
    """What Sort into media folders would move from the old flat model folders."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import media_sort

    return media_sort.plan(shared.path_manager, family_of=_family_of)


@router.post("/media-sort", dependencies=[Depends(require_owner_mode)])
def media_sort_run():
    """Move the old flat folders' files into models/<media>/<folder>, then rescan."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import media_sort

    from ruinedfooocus.app import async_worker

    if async_worker._active_job is not None:
        raise HTTPException(409, "Wait for the current job to finish before sorting models.")
    return media_sort.apply(shared.path_manager, shared.models, family_of=_family_of)


def _rescan(shared):
    """Find the model files again after some came, moved or went."""
    shared.path_manager.refresh_upscalers()
    shared.models.update_all_models()


@router.post("/refresh", dependencies=[Depends(require_owner_mode)])
def refresh_models():
    import ruinedfooocus.app.state as shared

    _rescan(shared)
    if not shared.models.offline:
        shared.models.start_metadata_updates()
    return {
        "checkpoints": len(shared.models.get_names("checkpoints")),
        "loras": len(shared.models.get_names("loras")),
        "embeddings": len(shared.models.get_names("embeddings")),
        "upscalers": len(shared.path_manager.upscaler_filenames),
    }


# --- Settings > Model Library --------------------------------------------------------


class LibraryPathsRequest(BaseModel):
    paths: list[str]


class LibraryCleanupRequest(LibraryPathsRequest):
    # True: deleted for good. False: set aside, Restore puts them back.
    permanent: bool = False


class LibraryRestoreRequest(BaseModel):
    batch: str


@router.get("/library", dependencies=[Depends(require_owner_mode)])
def model_library():
    """The last scan of every local model file, and the scan running now."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import model_library as library

    scan = library.status()
    result = library.last_result(shared.path_manager)
    return {
        "scan": scan,
        "result": result,
        "outdated": not scan["running"] and library.outdated(shared.path_manager, result),
        "quarantine": library.quarantined(shared.path_manager),
    }


@router.post("/library/scan", dependencies=[Depends(require_owner_mode)])
def model_library_scan():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import model_library as library

    return {"scan": library.start_scan(shared.path_manager, refresh=lambda: _rescan(shared))}


@router.post("/library/scan/cancel", dependencies=[Depends(require_owner_mode)])
def model_library_cancel():
    from ruinedfooocus.features.models import model_library as library

    return {"scan": library.cancel()}


@router.post("/library/cleanup/preview", dependencies=[Depends(require_owner_mode)])
def model_library_cleanup_preview(payload: LibraryPathsRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import model_library as library

    return library.preview_cleanup(shared.path_manager, payload.paths)


@router.post("/library/cleanup", dependencies=[Depends(require_owner_mode)])
def model_library_cleanup(payload: LibraryCleanupRequest):
    """Delete the previewed files, or set them aside (Restore puts them back)."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app import async_worker as worker
    from ruinedfooocus.features.models import model_library as library

    if getattr(worker, "_active_job", None) is not None:  # As the media sorter checks.
        raise HTTPException(409, "A job is running: move files when it has finished.")
    remove = library.delete if payload.permanent else library.quarantine
    result = remove(shared.path_manager, payload.paths)
    if result.get("moved") or result.get("deleted"):
        _rescan(shared)
    return result


@router.delete("/library/removed/{batch}", dependencies=[Depends(require_owner_mode)])
def model_library_delete_removed(batch: str):
    """Delete for good what was set aside in one batch."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import model_library as library

    try:
        return library.delete_batch(shared.path_manager, batch)
    except (OSError, ValueError) as error:
        raise HTTPException(404, "These files are not there any more.") from error


@router.post("/library/restore", dependencies=[Depends(require_owner_mode)])
def model_library_restore(payload: LibraryRestoreRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import model_library as library

    try:
        result = library.restore(shared.path_manager, payload.batch)
    except (OSError, ValueError) as error:
        raise HTTPException(404, "These files are not there any more.") from error
    if result["restored"]:
        _rescan(shared)
    return result
