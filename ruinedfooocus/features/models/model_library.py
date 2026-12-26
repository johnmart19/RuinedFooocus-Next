"""Settings > Model Library: every local model file, what it is, what runs it, what
it needs, where it came from, and what could be removed.

A scan only reads (headers, cached hashes, the Autodetect journal); moving files
to the quarantine is a separate, previewed action. Results are kept in the cache
folder, so the last scan survives a restart.
"""

from collections import defaultdict
import json
import os
import re
from pathlib import Path
import threading
import time

from ruinedfooocus.core.config_io import save_json
from ruinedfooocus.core.file_moves import move as file_move
from ruinedfooocus.core.model_folders import split_media_key

LIBRARY_FILE = "model-library.json"
QUARANTINE_DIR = "model-quarantine"
STARTED = time.time()

# Which installed model families run an adapter or part made for a base model
# (Civitai's base names and training metadata). Pony, Illustrious and NoobAI are
# SDXL lineages: the same architecture, so an SDXL model loads their LoRAs, though
# the publisher's recommended base gives the intended look.
LINEAGES = {
    "sdxl": "SDXL",
    "sdxl 1.0": "SDXL",
    "sdxl 0.9": "SDXL",
    "pony": "SDXL",
    "illustrious": "SDXL",
    "noobai": "SDXL",
    "sd 1.5": "SD15",
    "sd 1.4": "SD15",
    "sd15": "SD15",
    "anima": "Anima",
    "krea 2": "Krea2",
    "krea 2 turbo": "Krea2",
    "krea2": "Krea2",
    "moss image": "MOSSImage",
    "moss_image": "MOSSImage",
    "flux.1 d": "Flux",
    "flux.1 s": "Flux",
    "wan video 2.2 t2v-a14b": "Wan 2.2",
}
# Training metadata (ss_base_model_version) prefixes and their family.
TRAINING_BASES = (
    ("sdxl", "SDXL"),
    ("sd_v1", "SD15"),
    ("anima", "Anima"),
    ("krea2", "Krea2"),
    ("moss_image", "MOSSImage"),
)
# Models made from another family: LoRAs are published for the original.
BUILT_ON = {"RelayVSR": "Wan 2.2 5B"}
ADAPTER_KINDS = ("loras", "embeddings", "hypernetworks")
PART_KINDS = ("vae", "text_encoders", "clip_vision", "model_patches", "controlnets")

_STATE = {
    "running": False,
    "cancel": False,
    "stopped": False,
    "done": 0,
    "total": 0,
    "current": "",
    "started": None,
    "finished": None,
    "error": None,
}
_LOCK = threading.Lock()


def _library_path(manager):
    return Path(manager.model_paths["cache_path"]) / LIBRARY_FILE


def lineage(base):
    if not base:
        return None
    return LINEAGES.get(str(base).strip().casefold(), str(base))


def _training_family(path):
    """The family a LoRA's own training metadata names (no network)."""
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    try:
        meta = cached_safetensors_header(Path(path)).get("__metadata__") or {}
    except Exception:
        return None
    base = str(meta.get("ss_base_model_version") or "").casefold()
    for prefix, family in TRAINING_BASES:
        if base.startswith(prefix):
            return family
    return None


def status():
    with _LOCK:
        return dict(_STATE)


def cancel():
    with _LOCK:
        if _STATE["running"]:
            _STATE["cancel"] = True
    return status()


def last_result(manager):
    try:
        return json.loads(_library_path(manager).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def outdated(manager, result):
    """Whether files changed, or the app started, since the last scan: a new version
    can know a model the old scan didn't. Folder times only, so it costs nothing."""
    if not result:
        return True
    scanned = result.get("scanned") or 0
    if scanned < STARTED:
        return True
    for row in _roots(manager):
        if row["setting"] == "cache":
            continue
        for folder, _folders, _files in os.walk(row["path"]):
            try:
                if os.stat(folder).st_mtime > scanned:
                    return True
            except OSError:
                continue
    return False


def start_scan(manager, *, hash_files=True, refresh=None):
    """Scan in a background thread; status() follows it, cancel() stops it."""
    with _LOCK:
        if _STATE["running"]:
            return dict(_STATE)
        _STATE.update(
            running=True,
            cancel=False,
            stopped=False,
            done=0,
            total=0,
            current="",
            started=time.time(),
            finished=None,
            error=None,
        )

    def run():
        try:
            result = scan(manager, hash_files=hash_files, refresh=refresh)
            if result is None:
                with _LOCK:
                    _STATE["stopped"] = True
            else:
                path = _library_path(manager)
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(result), encoding="utf-8")
                os.replace(temporary, path)
        except Exception as error:  # Shown in Settings; the last result stays.
            with _LOCK:
                _STATE["error"] = f"{type(error).__name__}: {error}"
        finally:
            with _LOCK:
                _STATE.update(running=False, finished=time.time(), current="")

    threading.Thread(target=run, name="model-library-scan", daemon=True).start()
    return status()


def _progress(done, total, current):
    with _LOCK:
        _STATE.update(done=done, total=total, current=current)
        return not _STATE["cancel"]


def _autodetect_files(manager):
    """Files left in Autodetect, with why each stays."""
    from ruinedfooocus.features.models.model_inbox import (
        ACTIVE,
        MODEL_SUFFIXES,
        folders_in_use,
        unknown_reason,
    )

    kept = getattr(ACTIVE.get("sorter"), "kept", {}) or {}
    rows, in_use = [], folders_in_use(manager)
    for folder in manager.get_model_folders("inbox"):
        root = Path(folder)
        if not root.is_dir():
            continue
        # Model folders within the inbox; one above it holds every file of the inbox too.
        base = root.resolve()
        inside = {folder for folder in in_use if folder != base and folder.is_relative_to(base)}
        for path in sorted(root.rglob("*")):
            if not path.is_file() or not inside.isdisjoint(path.resolve().parents):
                continue
            if path.suffix.lower() in (".crdownload", ".part", ".tmp", ".download"):
                rows.append((path, "downloading", "Still downloading"))
            elif path.suffix.lower() in MODEL_SUFFIXES:
                reason = kept.get(str(path.resolve())) or unknown_reason(path)
                unknown = reason.startswith(("the model category is unknown", "its header"))
                kind = "review" if unknown else "unsupported"
                rows.append((path, kind, reason))
            else:
                rows.append((path, "not_model", "Not a model file (ignored by Autodetect)"))
    return rows


def _template_parts(path):
    """The part files (encoder, VAE, LoRA...) a model's own template loads, and the
    ones not installed."""
    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

    from ruinedfooocus.backends.comfy import template_classes

    try:
        # Its main template, its edit template and the template that ships the file:
        # Qwen Image Edit's 4-step LoRA is loaded only by its edit template.
        templates = {
            comfy_templates.template_for(Path(path)),
            comfy_templates.edit_template_for(Path(path)),
            template_classes.template_for_file(Path(path).name),
        } - {None}
        names = []
        for template in sorted(templates):
            for item in catalogue.required_files(template) or []:
                if item["name"] not in names:
                    names.append(item["name"])
        missing = comfy_templates.companion_files(Path(path))
        # Every other workflow the pages offer for it uses its parts too (Anima's
        # inpainting patch); those are optional, so they are never missing.
        workflows = [row[0] for row in comfy_templates.model_workflows(Path(path))]
        workflows.append(comfy_templates.inpaint_template_for(Path(path)))
        for template in filter(None, workflows):
            for item in catalogue.required_files(template) or []:
                if item["name"] not in names:
                    names.append(item["name"])
    except Exception:
        return [], []
    return names, missing


def scan(manager, *, hash_files=True, refresh=None):
    """{"items": [...], "summary": {...}, "roots": [...]} for every model file."""
    from ruinedfooocus.features.models.model_identity import cached_file_sha256
    from ruinedfooocus.features.models import library_files
    from ruinedfooocus.features.models.model_inbox import read_journal, referrer_domain
    from ruinedfooocus.server.routes.models import installed_items

    # Listing reads every header once (cached after): a stage of its own, so a
    # Stop pressed meanwhile takes effect as soon as it ends.
    _progress(0, 0, "")
    if refresh is not None:  # Files added or removed since the app listed them.
        refresh()
    installed = installed_items()
    if not _progress(0, 0, ""):
        return None
    leftovers = _autodetect_files(manager)
    journal = {}
    for row in read_journal(manager):
        journal[os.path.normcase(row["target"])] = row
    hash_cache = Path(manager.model_paths["cache_path"]) / "hashes"
    total = len(installed) + len(leftovers)
    items = []
    for index, entry in enumerate(installed):
        if not _progress(index, total, entry["name"]):
            return None
        path = Path(entry["path"])
        item = {
            "path": str(path),
            "name": entry["name"],
            "label": entry.get("display_name") or entry["name"],
            "kind": entry["kind"],
            "media": entry.get("media"),
            "family": entry.get("family"),
            "bytes": entry.get("size_bytes"),
            "status": "ready",
            "reasons": [],
            "missing": [],
            "uses": [],
            "used_by": [],
            **{key: entry[key] for key in ("parts", "file_bytes", "edit_only") if entry.get(key)},
        }
        record = journal.get(os.path.normcase(str(path)))
        if record:
            item["imported"] = {
                "from": record["source"],
                "time": record.get("time"),
                "reconstructed": bool(record.get("reconstructed")),
            }
        item["source"] = (record or {}).get("referrer") or referrer_domain(path)
        if hash_files and entry["kind"] != "chat":
            try:
                item["sha256"] = cached_file_sha256(path, hash_cache).lower()
            except Exception as error:
                item["reasons"].append(f"Could not read the file: {error}")
        items.append(item)
    for index, (path, kind, reason) in enumerate(leftovers, start=len(installed)):
        if not _progress(index, total, path.name):
            return None
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        items.append(
            {
                "path": str(path),
                "name": path.name,
                "label": path.name,
                "kind": "autodetect",
                "media": None,
                "family": None,
                "bytes": size,
                "status": {"unsupported": "unsupported", "downloading": "downloading"}.get(
                    kind, "not_model" if kind == "not_model" else "review"
                ),
                "reasons": [reason],
                "missing": [],
                "uses": [],
                "used_by": [],
                "source": referrer_domain(path),
            }
        )
    others = library_files.unlisted(_roots(manager), items)
    for row in others:
        if not _progress(total, total, row["name"]):
            return None
        if hash_files and row.get("shadowed"):
            try:
                row["sha256"] = cached_file_sha256(Path(row["path"]), hash_cache).lower()
            except Exception as error:
                row["reasons"].append(f"Could not read the file: {error}")
    items += others
    _link(items)
    library_files.link_chat(items, manager.get_model_folders("vision"))
    _progress(total, total, "")
    return {
        "scanned": time.time(),
        "items": items,
        "summary": summarize(items),
        "roots": _roots(manager),
    }


def _link(items):
    """Fill uses/used_by, missing parts, duplicates and each item's status."""
    from ruinedfooocus.features.generation import speed_loras

    models = [i for i in items if i["kind"] == "checkpoints" and not i.get("shadowed")]
    checkpoints = tuple(models)  # `models` is reused below for one family's list.
    by_name = defaultdict(list)
    for item in items:
        if not item.get("shadowed"):  # A hidden copy is loaded by nothing.
            by_name[item["name"].casefold()].append(item)
    loras = [item["name"] for item in items if item["kind"] == "loras"]
    families = defaultdict(list)
    for model in models:
        families[lineage(model.get("family"))].append(model)
        names, missing = _template_parts(model["path"])
        # Components knows the user's choices (an installed alternative chosen
        # there is not missing), the published sizes, and what fits each slot.
        from_components = _missing_components(model["name"]) if missing else None
        model["missing"] = (
            from_components
            if from_components is not None
            else [
                {
                    "name": part["name"],
                    "folder": part.get("folder"),
                    "bytes": part.get("bytes"),
                    "alternatives": [],
                }
                for part in missing
            ]
        )
        if model["missing"]:
            model["status"] = "missing_parts"
        speed = speed_loras.for_model(model["name"], loras)
        if speed and speed["lora"]:
            names = [*names, speed["lora"]]
        for name in names:
            for part in by_name.get(name.casefold(), ()):
                if part is not model and part["kind"] != "checkpoints":
                    model["uses"].append(part["name"])
                    part["used_by"].append(model["name"])
    for item in items:
        if item["kind"] in ("checkpoints", "chat", "autodetect") or item.get("shadowed"):
            continue
        family = lineage(item.get("family"))
        if not family and item["kind"] in ADAPTER_KINDS:
            family = _training_family(item["path"])
            item["family"] = item.get("family") or family
        if item["kind"] == "hypernetworks" and not family:
            family = "SD15"  # Hypernetworks are an SD 1.x technique.
        if not family and item["kind"] == "loras":
            # No base named anywhere: the installed model whose layers it targets.
            family = _layer_family(item, checkpoints)
            item["family"] = item.get("family") or family
        models = families.get(family, ()) if family else ()
        fits = [model["name"] for model in models]
        item["compatible"] = fits
        runnable = [model for model in models if model["status"] != "missing_parts"]
        if len(item["used_by"]) > 1:
            item["status"] = "shared"
        elif item["used_by"] or runnable:
            item["status"] = "ready"
        elif fits and item["kind"] in ADAPTER_KINDS:
            # Its base is installed but can't run yet: say which and why.
            item["status"] = "needs_base"
            item["reasons"].append(f"Its model is missing parts: {', '.join(fits)}")
        elif item["kind"] in ADAPTER_KINDS and family and _family_retired(family):
            # No base model to find: RF runs nothing of this family (SD 1.x...).
            item["status"] = "unsupported"
            item["reasons"].append(f"Made for {family}, a model type RF has no workflow for")
        elif item["kind"] in ADAPTER_KINDS:
            item["status"] = "needs_base"
            item["reasons"].append(
                f"No installed {family or 'compatible'} model runs it"
                if family
                else "Its base model is not known"
            )
        elif item["kind"] in PART_KINDS:
            item["status"] = "ready"
            # Usable, just not any installed model's default part: say how to use it.
            item["reasons"].append(
                "No installed model's workflow uses it"
                if item["kind"] == "model_patches"
                else "Not the default part of an installed model; pick it for one in Components"
            )
    hashes = defaultdict(list)
    for item in items:
        if item.get("sha256"):
            hashes[item["sha256"]].append(item)
    for copies in hashes.values():
        if len(copies) > 1:
            for item in copies:
                item["duplicates"] = [other["path"] for other in copies if other is not item]
                # With a copy RF never loads, that one is the spare.
                spare = item.get("shadowed") or not any(c.get("shadowed") for c in copies)
                if spare and item["status"] in ("ready", "needs_base"):
                    item["status"] = "duplicate"


def _layer_family(item, models):
    """The family whose layers a LoRA patches. RelayVSR is a Wan 2.2 5B with one more
    input: a LoRA fits both, and is Wan's."""
    from ruinedfooocus.features.models.lora_compat import layer_fit

    for model in models:
        if model.get("family") and layer_fit(model["path"], item["path"]):
            family = lineage(model["family"])
            return BUILT_ON.get(family, family)
    return None


def _family_retired(family):
    try:
        from ruinedfooocus.features.models.image_scope import retired_family

        return retired_family(family)
    except Exception:
        return False


def _missing_components(checkpoint):
    """The model's missing parts as Components sees them, or None when it can't say."""
    try:
        from ruinedfooocus.server.routes.models import get_checkpoint_components

        components = get_checkpoint_components(checkpoint)
        rows = components["inventory"]["rows"]
    except Exception:
        return None
    candidates = components.get("candidates") or {}
    return [
        {
            "name": row["filename"],
            "folder": row.get("category"),
            "bytes": row.get("bytes") or row.get("published_bytes"),
            # A compatible file already here: choosing it in Components skips the download.
            "alternatives": [
                c["name"]
                for c in candidates.get(row["key"], ())
                if c.get("compatibility") == "compatible"
            ],
        }
        for row in rows
        if row.get("status") == "Missing"
    ]


def summarize(items):
    counts, sizes = defaultdict(int), defaultdict(int)
    for item in items:
        counts[item["status"]] += 1
        sizes[item["status"]] += item.get("bytes") or 0
    return {
        "files": len(items),
        "bytes": sum(item.get("bytes") or 0 for item in items),
        "counts": dict(counts),
        "bytes_by_status": dict(sizes),
    }


def _roots(manager):
    """Configured model folders, with the ones that are not there (an unplugged
    drive) told apart from empty ones."""
    rows, seen = [], set()
    for key, value in manager.paths.items():
        if not key.startswith("path_") or key in ("path_outputs", "path_preview", "path_presets"):
            continue
        if split_media_key(key):
            continue  # Read with its type: get_model_folders puts them in.
        # The folders RF really uses: a setting maps to media folders as well
        # (models/loras is read as models/images/loras, models/video/loras...).
        folders = None
        if hasattr(manager, "get_model_folders"):
            try:
                folders = manager.get_model_folders(key.removeprefix("path_"))
            except Exception:
                folders = None
        for folder in folders or (value if isinstance(value, list) else [value]):
            try:
                resolved = Path(manager.get_abspath(folder))
            except Exception:
                continue
            if str(resolved) in seen:
                continue
            seen.add(str(resolved))
            exists = resolved.exists()
            drive = Path(resolved.anchor).exists()
            rows.append(
                {
                    "setting": key.removeprefix("path_"),
                    "path": str(resolved),
                    "available": exists,
                    "drive_available": drive,
                    # Missing drive: an unplugged disk. Not created: an old or unused
                    # folder RF makes when something goes there.
                    "state": "ok" if exists else "missing_drive" if not drive else "not_created",
                }
            )
    return rows


# --- Cleanup: files are deleted, or set aside in a folder they can come back from ----


def _quarantine_root(manager):
    from ruinedfooocus.core.paths import data_path

    return Path(data_path(QUARANTINE_DIR))


def _model_roots(manager):
    roots = []
    for row in _roots(manager):
        roots.append(Path(row["path"]))
    return roots


def _active_destinations():
    """Files a download is writing now: never moved."""
    try:
        from ruinedfooocus.server.routes import models as routes
    except Exception:
        return set()
    with routes._DOWNLOADS_LOCK:
        return {
            os.path.normcase(str(Path(rec["destination"]).resolve()))
            for rec in routes._DOWNLOADS.values()
            if rec.get("status") in ("downloading", "paused") and rec.get("destination")
        }


def preview_cleanup(manager, paths):
    """What removing these files would do, and what blocks it.
    Read from the last scan, then rechecked against the files as they are now."""
    result = last_result(manager) or {"items": []}

    def norm(path):
        return os.path.normcase(str(Path(path).resolve()))

    by_path = {norm(item["path"]): item for item in result["items"]}
    # A split chat model goes with all its parts, which have no row of their own.
    for item in result["items"]:
        for part in item.get("parts", ()):
            by_path[norm(part)] = {**item, "parts": [], "file_bytes": None}
    paths = list(
        dict.fromkeys(
            part
            for path in paths
            for part in [path, *(by_path.get(norm(path)) or {}).get("parts", ())]
        )
    )
    chosen = {os.path.normcase(str(Path(path).resolve())) for path in paths}
    downloading = _active_destinations()
    roots = [os.path.normcase(str(root.resolve())) for root in _model_roots(manager)]
    rows, reclaim = [], 0
    for path in paths:
        resolved = Path(path).resolve()
        key = os.path.normcase(str(resolved))
        item = by_path.get(key)
        blocked = []
        if item is None:
            blocked.append("Not in the last scan: scan again first")
        if not resolved.is_file():
            blocked.append("The file is not there")
        elif item and item.get("file_bytes", item.get("bytes")) not in (
            None,
            resolved.stat().st_size,
        ):
            blocked.append("The file changed since the scan: scan again first")
        if not any(key.startswith(root + os.sep) for root in roots):
            blocked.append("Outside the configured model folders")
        if key in downloading:
            blocked.append("A download is writing it")
        users = list((item or {}).get("used_by", []))
        other_users = [
            name
            for name in users
            if not any(
                norm(i["path"]) in chosen
                for i in result["items"]
                if i["name"] == name and i["kind"] in ("checkpoints", "chat")
            )
        ]
        if other_users:
            blocked.append("Used by " + ", ".join(other_users))
        if item and item.get("status") in ("downloading",):
            blocked.append("Still downloading")
        # A model's own parts that nothing else uses become unused (not moved).
        orphans = []
        if item and item["kind"] in ("checkpoints", "chat") and not item.get("shadowed"):
            for part in result["items"]:
                if item["name"] in part.get("used_by", []) and len(part["used_by"]) == 1:
                    orphans.append(part["name"])
        size = resolved.stat().st_size if resolved.is_file() else 0
        if not blocked:
            reclaim += size
        rows.append(
            {
                "path": str(resolved),
                "name": resolved.name,
                "bytes": size,
                "blocked": blocked,
                "parts_left_unused": orphans,
            }
        )
    return {"rows": rows, "reclaimable_bytes": reclaim}


def _side_files(path):
    """The preview, Civitai info and trigger words kept beside a model file. A name that
    another model file (or a download) in the folder shares may be the other one's: left out."""
    from ruinedfooocus.features.models.library_files import SUFFIXES
    from ruinedfooocus.features.models.media_sort import _UNFINISHED
    from ruinedfooocus.features.models.model_inbox import SIDECAR_SUFFIXES

    path = Path(path)
    stem = path.stem.casefold()
    shared = any(
        other != path
        and (
            (other.suffix.lower() in SUFFIXES and other.stem.casefold() == stem)
            or (other.suffix.lower() in _UNFINISHED and Path(other.stem).stem.casefold() == stem)
        )
        for other in path.parent.iterdir()
    )
    names = [path.name + suffix for suffix in SIDECAR_SUFFIXES]
    if not shared:
        names += [path.stem + suffix for suffix in SIDECAR_SUFFIXES]
    found = [path.with_name(name) for name in dict.fromkeys(names)]
    return [side for side in found if side.is_file() and not side.is_symlink()]


def delete(manager, paths):
    """Delete the previewed files that nothing blocks: their space is free at once."""
    preview = preview_cleanup(manager, paths)
    deleted = []
    for row in preview["rows"]:
        if row["blocked"]:
            continue
        path = Path(row["path"])
        try:
            sides = _side_files(path)
            path.unlink()
        except OSError as error:  # Loaded by RF or open in another program.
            row["blocked"].append(f"Could not delete it: {error.strerror or error}")
            continue
        deleted.append({"from": row["path"], "bytes": row["bytes"]})
        for side in sides:
            try:
                side.unlink()
            except OSError:  # The model is gone; a small file in use may stay.
                pass
    return {"deleted": deleted, "rows": preview["rows"]}


def _new_batch(manager):
    """A folder of its own for this removal, named by the time."""
    moment = time.time()
    while True:
        batch = time.strftime("%Y%m%d-%H%M%S", time.localtime(moment))
        folder = _quarantine_root(manager) / batch
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            moment += 1


def quarantine(manager, paths):
    """Set the previewed files that nothing blocks aside, recording where each came from;
    they take up their space until ``delete_batch``."""
    preview = preview_cleanup(manager, paths)
    free = [row for row in preview["rows"] if not row["blocked"]]
    if not free:
        return {"batch": None, "moved": [], "rows": preview["rows"]}
    folder = _new_batch(manager)
    moved = []
    for row in free:
        source = Path(row["path"])
        number = f"{len(moved):03d}"
        entry = {
            "from": str(source),
            "to": str(folder / f"{number}-{source.name}"),
            "bytes": row["bytes"],
        }
        try:
            sides = [
                {"from": str(side), "to": str(folder / f"{number}-{side.name}")}
                for side in _side_files(source)
            ]
            if sides:
                entry["sides"] = sides
            # Written before the move: after a power cut the file can still be put back.
            save_json(folder / "manifest.json", [*moved, entry])
            file_move(source, entry["to"])
        except OSError as error:
            row["blocked"].append(f"Could not move it: {error}")
            continue
        for side in sides:
            try:
                file_move(side["from"], side["to"])
            except OSError:  # In use: it stays, and Restore puts the model beside it.
                pass
        moved.append(entry)
    if not moved:
        _drop_empty(folder)
    return {"batch": folder.name if moved else None, "moved": moved, "rows": preview["rows"]}


def _batch_files(folder):
    """The files set aside in a batch, each with where it came from. Side files are part of
    their model's row ("sides"), or rows of their own once the model is not there."""
    try:
        listed = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        listed = []
    rows, known = [], set()
    for row in listed:
        sides = [side for side in row.get("sides", ()) if Path(side["to"]).is_file()]
        known.update(Path(one["to"]).name for one in (row, *row.get("sides", ())))
        if Path(row["to"]).is_file():
            rows.append({**row, "sides": sides} if sides else row)
        else:
            rows += [{**side, "bytes": Path(side["to"]).stat().st_size} for side in sides]
    # A file without a record is still shown, so that it does not take up space unseen.
    for path in sorted(folder.iterdir()):
        if path.is_file() and re.match(r"\d{3}-", path.name) and path.name not in known:
            rows.append({"from": path.name[4:], "to": str(path), "bytes": path.stat().st_size})
    return rows


def quarantined(manager):
    """Batches in the quarantine, newest first, with their files."""
    root = _quarantine_root(manager)
    batches = []
    for folder in sorted(root.glob("*"), reverse=True) if root.is_dir() else []:
        try:
            files = _batch_files(_batch_folder(manager, folder.name))
        except (OSError, ValueError):
            continue
        if files:
            batches.append(
                {"batch": folder.name, "files": files, "bytes": sum(r["bytes"] for r in files)}
            )
    return batches


def _batch_folder(manager, batch):
    """A batch's folder, by the name RF gave it (a date and time) and nothing else."""
    if not re.fullmatch(r"\d{8}-\d{6}", str(batch)):
        raise ValueError("unknown name")
    return _quarantine_root(manager) / batch


def _drop_empty(folder):
    """Remove a batch with nothing left in it: only its manifest remains, written by RF."""
    if any(entry.is_file() for entry in folder.rglob("*") if entry.name != "manifest.json"):
        return
    (folder / "manifest.json").unlink(missing_ok=True)
    for entry in sorted(folder.rglob("*"), reverse=True):
        if entry.is_dir():
            entry.rmdir()
    folder.rmdir()


def delete_batch(manager, batch):
    """Delete what was set aside in one batch: only the files its manifest lists there."""
    folder = _batch_folder(manager, batch)
    deleted, kept = [], []
    for row in _batch_files(folder):
        path = Path(row["to"])
        if path.resolve().parent != folder.resolve():
            continue
        try:
            path.unlink()
        except OSError as error:
            kept.append({**row, "reason": f"Could not delete it: {error.strerror or error}"})
            continue
        deleted.append(row)
        for side in row.get("sides", ()):
            path = Path(side["to"])
            if path.resolve().parent == folder.resolve():
                try:
                    path.unlink()
                except OSError:  # In use: it stays listed here on its own.
                    pass
    _drop_empty(folder)
    return {"deleted": deleted, "kept": kept}


def restore(manager, batch):
    """Put a batch's files back where they were; one whose place is taken stays."""
    folder = _batch_folder(manager, batch)
    restored, kept = [], []
    for row in _batch_files(folder):
        source, target = Path(row["to"]), Path(row["from"])
        if not target.is_absolute():
            reason = f"Could not move it: its folder is not recorded; it is {source}"
            kept.append({**row, "reason": reason})
            continue
        if target.exists():
            kept.append({**row, "reason": "Another file is there now"})
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            file_move(source, target)
        except OSError as error:
            kept.append({**row, "reason": f"Could not move it: {error}"})
            continue
        restored.append(row)
        for side in row.get("sides", ()):
            if not Path(side["from"]).exists():
                try:
                    file_move(side["to"], side["from"])
                except OSError:  # It stays listed here on its own.
                    pass
    _drop_empty(folder)
    return {"restored": restored, "kept": kept}
