"""Bounded, allowlisted cleanup of derived records, never runtime/input trees."""

from dataclasses import dataclass
from contextlib import closing
import json
from itertools import islice
from pathlib import Path
import re
import stat
import time

from ruinedfooocus.core.cache_contract import (
    canonical_path_key,
    configured_cache_root,
    library_thumbnail_root,
    owned_library_thumbnail,
    resolved_path,
)
from ruinedfooocus.core.paths import data_path
from ruinedfooocus.core.preparation import (
    RETAINED_PART_FILES,
    PreparationBusy,
    hub_partials,
    preparation_service,
)

MAX_ENTRIES = 5000
# RF's temp folder is the TEMP of the app and every program it starts (pip, llama.cpp,
# audio.cpp): a file written in the last minutes may belong to one still running.
RECENT_TEMP_SECONDS = 600
_DIGEST = re.compile(r"[0-9a-fA-F]{64}")
_PUBLISHER_PREVIEW = re.compile(r"[0-9a-f]{24}\.jpeg")


@dataclass(frozen=True)
class Category:
    id: str
    label: str
    paths: tuple
    protected: bool
    reason: str


def cache_roots(manager=None):
    result = {}
    for path in (configured_cache_root(manager), data_path("cache")):
        result.setdefault(canonical_path_key(path), path)
    return tuple(result.values())


def _categories(manager):
    configured = configured_cache_root(manager)
    data = data_path("cache")
    roots = cache_roots(manager)
    return (
        Category(
            "model-hashes",
            "Model hash records",
            (configured / "hashes",),
            False,
            "Regenerated from local model files. Legacy records are retained.",
        ),
        Category(
            "library-index",
            "Gallery index",
            (configured / "images.db",),
            False,
            "Refresh Gallery to rebuild metadata. Original images are preserved.",
        ),
        Category(
            "library-thumbnails",
            "Gallery thumbnails",
            (library_thumbnail_root(configured),),
            False,
            "Regenerated when browsing Gallery. Original images are preserved.",
        ),
        Category(
            "startup-checks",
            "Startup verification",
            (data / "dependency-checks.json",),
            False,
            "Recheck the current environment on next startup.",
        ),
        Category(
            "artwork",
            "Model artwork and metadata",
            tuple(
                root / name
                for root in roots
                for name in ("checkpoints", "loras", "embeddings", "card-previews")
            ),
            True,
            "Retained for offline browsing and user artwork.",
        ),
        Category(
            "model-sources",
            "Verified model source records",
            tuple(root / "model-sources" for root in roots),
            True,
            "Retained to reuse verified source identities without rehashing model files.",
        ),
        Category(
            "catalogue-previews",
            "Publisher model artwork",
            # Written by popular_models.preview_path under the catalogue cache.
            tuple(root / "popular" / "catalogue-previews" / "popular" for root in roots),
            False,
            "Downloaded artwork is refreshed when you browse the catalogue online.",
        ),
        Category(
            "catalogue-lists",
            "Model catalogue lists",
            tuple(root / "popular" / "popular-models" for root in roots),
            False,
            "Lists fetched from Civitai and Hugging Face; fetched again when you browse "
            "the catalogue online.",
        ),
        Category(
            "temporary-files",
            "Temporary files",
            tuple(
                root / name
                for root in roots
                for name in ("tmp", "conversions", "comfy-output", "3d-posters", "3d-views")
            ),
            False,
            "Converted media, ComfyUI's working output, 3D poster images and temporary "
            "files. Your results in outputs are kept. Not while a job runs.",
        ),
        Category(
            "gpu-kernel-caches",
            "GPU kernel caches",
            (data / "gpu-kernels",),
            False,
            "Compiled GPU kernels (MIOpen, Triton, CUDA). Built again on the next "
            "generations, which are slower once. Not while a job runs.",
        ),
        Category(
            "download-chunks",
            "Download chunk cache",
            (data / "downloads",),
            False,
            "Pieces of finished Hugging Face downloads. Installed models are kept.",
        ),
        Category(
            "caption-models",
            "Caption models (Hugging Face cache)",
            (data / "huggingface-hub", data / "torch-hub"),
            False,
            "Florence-2, BLIP, the anime tagger and other helper models fetched through "
            "Hugging Face; downloaded again when next used. Not while a job runs.",
        ),
        Category(
            "native-image-previews",
            "Native image display previews",
            tuple(root / "native-image-previews" for root in roots),
            True,
            "May be used by active Gallery views and image workflows.",
        ),
        Category(
            "native-image-exports",
            "Exported image results",
            tuple(root / "native-image-exports" for root in roots),
            True,
            "User export results may still be displayed, downloaded or saved.",
        ),
        Category(
            "inputs",
            "Uploads and Chat inputs",
            tuple(root / name for root in roots for name in ("uploads", "embeds", "rag")),
            True,
            "May be required by active or saved workflows.",
        ),
        Category(
            "logs",
            "Logs",
            # Only the *.log files: the server folders also hold the servers themselves.
            tuple(
                root / name
                for root in roots
                for name in ("audio.cpp", "llama.cpp", "downloads/hf-xet/logs")
            ),
            False,
            "What audio.cpp's and llama.cpp's servers and Hugging Face downloads printed. "
            "A log still being written is kept.",
        ),
        Category(
            "retained-download-parts",
            "Retained download parts",
            (configured / "preparation",),
            False,
            "Clear bytes kept for retry or resume. Active transfers and installed models are preserved.",
        ),
        Category(
            "pending",
            "Downloads and Inbox state",
            tuple(root / name for root in roots for name in ("preparation", "inbox")),
            True,
            "Retains active downloads and resumable work.",
        ),
        Category(
            "runtimes",
            "Installed runtimes and recovery",
            tuple(
                root / name
                for root in roots
                for name in (
                    "llama.cpp",
                    "sdcpp",
                    "onnx",
                    "installer-tools",
                    "package-plans",
                    "clip-interrogator",
                    "qwen-image-2.1-pe",
                    "themes",
                    "chat_sources",
                )
            ),
            True,
            "Managed by the matching runtime, model or source action.",
        ),
    )


def _protected_roots(manager):
    roots = [data_path("settings"), data_path("models"), data_path("outputs")]
    for key, value in getattr(manager, "model_paths", {}).items():
        if key in {"cache_path", "diffusers_cache_path"}:
            continue
        for path in value if isinstance(value, (tuple, list)) else (value,):
            if isinstance(path, (str, Path)):
                roots.append(Path(path).expanduser().resolve())
    profile = getattr(manager, "settings_path", None)
    if profile:
        roots.append(Path(profile).resolve().parent)
    return roots


def _linked(path):
    status = path.lstat()
    return stat.S_ISLNK(status.st_mode) or bool(getattr(status, "st_file_attributes", 0) & 0x400)


def _safe_path(path, root, protected):
    """Do not follow child symlinks/junctions or aliases into protected stores."""
    original, root = Path(path).absolute(), resolved_path(root)
    try:
        cursor = original
        root_key = canonical_path_key(root)
        while True:
            if _linked(cursor):
                return False
            if canonical_path_key(cursor) == root_key:
                break
            if cursor.parent == cursor:
                return False
            cursor = cursor.parent
        resolved = resolved_path(original)
        if not resolved.is_relative_to(root):
            return False
        return not any(
            resolved.is_relative_to(parent) or parent.is_relative_to(resolved)
            for parent in protected
        )
    except OSError:
        return False


def _files(paths, limit=MAX_ENTRIES):
    """One bounded snapshot; links are counted as skipped, never traversed."""
    visited = 0
    stack = list(paths)
    while stack:
        path = stack.pop()
        try:
            if not path.exists() or _linked(path):
                continue
            if path.is_dir():
                for child in path.iterdir():
                    visited += 1
                    if visited > limit:
                        return
                    stack.append(child)
            elif path.is_file():
                visited += 1
                if visited > limit:
                    return
                yield path
        except OSError:
            continue


def maintenance_categories(manager=None):
    rows = []
    categories = _categories(manager)
    # Leftover download bytes are listed (and cleared) once, under their own row;
    # the downloads row counts only what active and queued downloads still use.
    clearable = {
        canonical_path_key(path)
        for category in categories
        if category.id == "retained-download-parts"
        for path in _retained_parts(category.paths[0])
    }
    for category in categories:
        files = total = 0
        if category.id == "retained-download-parts":
            paths = _retained_parts(category.paths[0])
        elif category.id == "pending":
            paths = (
                path for path in _files(category.paths) if canonical_path_key(path) not in clearable
            )
        elif category.id == "catalogue-previews":
            paths = _publisher_previews(category.paths)
        elif category.id == "logs":
            paths = _log_files(category.paths)
        else:
            paths = _files(category.paths)
        for path in paths:
            try:
                total += path.stat().st_size
                files += 1
            except OSError:
                pass
        rows.append(
            {
                "id": category.id,
                "label": category.label,
                "bytes": total,
                "files": files,
                "protected": category.protected,
                "reason": category.reason,
                "bounded": True,
            }
        )
    return rows


def _log_files(directories):
    """The server logs directly in each folder (server.log, server-<port>.log and
    their rotated copies), never the binaries beside them."""
    for directory in directories:
        if not directory.is_dir() or _linked(directory):
            continue
        for path in islice(directory.iterdir(), MAX_ENTRIES):
            if ".log" in path.suffixes and path.is_file() and not _linked(path):
                yield path


def _live_logs():
    """Logs a running server still writes. Windows refuses to delete them; Linux would
    unlink them under the server, which then writes where nobody reads."""
    import sys

    live = []
    llama = sys.modules.get("ruinedfooocus.backends.llama.llama_server")
    if llama is not None:
        live.extend(llama.live_logs())
    audio = sys.modules.get("ruinedfooocus.backends.audiocpp.server")
    if audio is not None and audio.running():
        live.append(audio._cache() / "server.log")
    return {canonical_path_key(path) for path in live}


def _clear_logs(category, roots, protected):
    result = {"removed": 0, "bytes": 0, "skipped": 0, "errors": []}
    live = _live_logs()
    for path in list(_log_files(category.paths)):
        if canonical_path_key(path) in live:
            result["skipped"] += 1  # A running server's log.
            continue
        root = next(
            (r for r in roots if resolved_path(path).is_relative_to(resolved_path(r))), None
        )
        if root is None or not _safe_path(path, root, protected):
            result["skipped"] += 1
            continue
        try:
            size = path.stat().st_size
            path.unlink()
            result["removed"] += 1
            result["bytes"] += size
        except FileNotFoundError:
            continue
        except PermissionError:  # The running server's log.
            result["skipped"] += 1
        except OSError as error:
            result["skipped"] += 1
            if len(result["errors"]) < 5:
                result["errors"].append(f"{path.name}: {error.strerror or error}")
    return result


def _retained_parts(directory):
    if not directory.is_dir() or _linked(directory):
        return
    for staging in islice(directory.iterdir(), MAX_ENTRIES):
        if not _DIGEST.fullmatch(staging.name) or not staging.is_dir() or _linked(staging):
            continue
        for name in RETAINED_PART_FILES:
            path = staging / name
            if path.is_file() and not _linked(path):
                yield path
        # Finished downloads that never reached the models folder (the app stopped
        # in between); an active job's folder is skipped by idle_staging.
        for path in staging.glob("hub-http-*.complete"):
            if path.is_file() and not _linked(path):
                yield path
        # huggingface_hub's partial files (resumable Hugging Face downloads).
        yield from hub_partials(staging)


def _publisher_previews(directories):
    for directory in directories:
        if not directory.is_dir() or _linked(directory):
            continue
        for path in islice(directory.iterdir(), MAX_ENTRIES):
            if _PUBLISHER_PREVIEW.fullmatch(path.name) and path.is_file() and not _linked(path):
                yield path


def _clear_retained_parts(directory, root, protected, service, cancelled):
    result = {"removed": 0, "bytes": 0, "skipped": 0, "errors": []}
    for path in _retained_parts(directory):
        if cancelled is not None and cancelled.is_set():
            result["cancelled"] = True
            break
        if not _safe_path(path, root, protected):
            result["skipped"] += 1
            continue
        try:
            with service.idle_staging(path.parent):
                if _safe_path(path, root, protected):
                    size = path.stat().st_size
                    path.unlink()
                    result["removed"] += 1
                    result["bytes"] += size
                else:
                    result["skipped"] += 1
        except PreparationBusy:
            result["skipped"] += 1
        except OSError as error:
            result["errors"].append(f"{path.name}: {error}")
    return result


def _owned_json(path, category):
    try:
        with path.open("rb") as source:
            data = source.read(64 * 1024 + 1)
        if len(data) > 64 * 1024:
            return False
        value = json.loads(data)
        if not isinstance(value, dict):
            return False
        if category == "model-hashes":
            from ruinedfooocus.core.cache_contract import record_key

            identity = value.get("identity")
            payload = value.get("payload")
            return (
                type(value.get("schema_version")) is int
                and value["schema_version"] == 1
                and value.get("namespace") == "model-sha256"
                and isinstance(identity, dict)
                and set(identity)
                == {"canonical_path", "size", "mtime_ns", "ctime_ns", "parser_version"}
                and isinstance(identity.get("canonical_path"), str)
                and bool(identity["canonical_path"])
                and all(
                    type(identity.get(key)) is int and identity[key] >= 0
                    for key in ("size", "mtime_ns", "ctime_ns")
                )
                and type(identity.get("parser_version")) is int
                and identity["parser_version"] == 1
                and isinstance(payload, dict)
                and isinstance(payload.get("sha256"), str)
                and _DIGEST.fullmatch(payload["sha256"]) is not None
                and path.name == record_key("model-sha256", identity) + ".json"
            )
        return bool(value) and all(
            isinstance(key, str) and isinstance(digest, str) and _DIGEST.fullmatch(digest)
            for key, digest in value.items()
        )
    except (OSError, ValueError, UnicodeError):
        return False


# Categories cleared as whole folders: everything in them is RF's own working data.
_TREE_CATEGORIES = frozenset(
    {"catalogue-lists", "temporary-files", "gpu-kernel-caches", "download-chunks", "caption-models"}
)
# Folders whose files a running or queued job may still read or hold open.
_NEEDS_IDLE = frozenset({"temporary-files", "gpu-kernel-caches", "caption-models"})


def _jobs_active() -> bool:
    import sys

    lifecycle = sys.modules.get("ruinedfooocus.app.resource_lifecycle")
    registry = getattr(lifecycle, "registry", None)
    if registry is None:
        return False
    with registry.condition:
        return any(not item.finished for item in registry.jobs.values())


def _clear_tree(category, roots, protected, cancelled=None):
    """Delete the files under each folder of ``category`` (never through a link or
    into a protected store); folders that empty out go too."""
    result = {"removed": 0, "bytes": 0, "skipped": 0, "errors": []}
    if category.id in _NEEDS_IDLE and _jobs_active():
        result["skipped"] += 1
        result["errors"].append("A job is running or queued; clear these when it finishes.")
        return result
    for folder in category.paths:
        if cancelled is not None and cancelled.is_set():
            result["cancelled"] = True
            return result
        if not folder.is_dir():
            continue
        root = next(
            (r for r in roots if resolved_path(folder).is_relative_to(resolved_path(r))), None
        )
        if root is None or not _safe_path(folder, root, protected):
            result["skipped"] += 1
            continue
        is_temp = folder.name == "tmp"
        now = time.time()
        for path in list(_files((folder,))):
            if not _safe_path(path, root, protected):
                result["skipped"] += 1
                continue
            try:
                status = path.stat()
                if is_temp and now - status.st_mtime < RECENT_TEMP_SECONDS:
                    result["skipped"] += 1  # Likely a running program's file.
                    continue
                path.unlink()
                result["removed"] += 1
                result["bytes"] += status.st_size
            except FileNotFoundError:  # Its program removed it first.
                continue
            except PermissionError:  # Open in a running program: kept, not an error.
                result["skipped"] += 1
            except OSError as error:
                result["skipped"] += 1
                if len(result["errors"]) < 5:
                    result["errors"].append(f"{path.name}: {error.strerror or error}")
        for directory in sorted(
            (p for p in folder.rglob("*") if p.is_dir() and not _linked(p)),
            key=lambda p: len(p.parts),
            reverse=True,
        ):
            try:
                directory.rmdir()
            except OSError:
                pass
        folder.mkdir(parents=True, exist_ok=True)
    return result


def clear_category(
    category_id, manager=None, *, service=preparation_service, selected_paths=None, cancelled=None
):
    categories = {item.id: item for item in _categories(manager)}
    category = categories.get(category_id)
    if category is None or category.protected:
        raise ValueError("Choose a derived cache category that can be cleared")
    protected = _protected_roots(manager)
    result = {"removed": 0, "bytes": 0, "skipped": 0, "errors": []}
    root = data_path("cache") if category_id == "startup-checks" else configured_cache_root(manager)
    if category_id == "logs":
        return _clear_logs(category, cache_roots(manager), protected)
    if category_id == "retained-download-parts":
        return _clear_retained_parts(category.paths[0], root, protected, service, cancelled)
    if category_id in _TREE_CATEGORIES:
        return _clear_tree(category, cache_roots(manager), protected, cancelled)
    selected = (
        None if selected_paths is None else {canonical_path_key(path) for path in selected_paths}
    )
    # Only direct owned directories or exact marker/index are eligible; never recurse.
    if category_id == "catalogue-previews":
        candidates = _publisher_previews(category.paths)
    elif category_id in {"model-hashes", "library-thumbnails"}:
        directory = category.paths[0]
        if not directory.is_dir():
            return result
        if not _safe_path(directory, root, protected):
            result["skipped"] += 1
            return result
        if category_id == "library-thumbnails":
            try:
                with service.artifact_lease(directory, write=True, blocking=False):
                    return _clear_thumbnails(
                        directory, root, protected, selected=selected, cancelled=cancelled
                    )
            except PreparationBusy:
                result["skipped"] += 1
                return result
            except OSError as error:
                result["errors"].append(f"{directory.name}: {error}")
                return result
        candidates = list(islice(directory.glob("*.json"), MAX_ENTRIES))
    else:
        candidates = category.paths
    for path in candidates:
        if category_id == "catalogue-previews":
            root = path.parent.parent.parent
        if cancelled is not None and cancelled.is_set():
            result["cancelled"] = True
            return result
        if selected is not None and canonical_path_key(path) not in selected:
            continue
        if not path.exists():
            continue
        if not _safe_path(path, root, protected):
            result["skipped"] += 1
            continue
        try:
            with service.artifact_lease(path, write=True, blocking=False):
                if not _safe_path(path, root, protected):
                    result["skipped"] += 1
                    continue
                if category_id == "library-index":
                    import sqlite3

                    with closing(sqlite3.connect(path, timeout=0)) as connection, connection:
                        if connection.execute("PRAGMA user_version").fetchone()[0] not in (0, 2):
                            result["skipped"] += 1
                            continue
                        columns = {
                            row[1] for row in connection.execute("PRAGMA table_info(images)")
                        }
                        if not {"fullpath", "path", "json"} <= columns:
                            result["skipped"] += 1
                            continue
                        connection.execute("DELETE FROM images")
                        if connection.execute(
                            "SELECT 1 FROM sqlite_master WHERE name='library_snapshot'"
                        ).fetchone():
                            connection.execute(
                                "UPDATE library_snapshot SET revision=0,roots='[]' WHERE id=1"
                            )
                    result["removed"] += 1
                elif category_id == "catalogue-previews" or _owned_json(path, category_id):
                    size = path.stat().st_size
                    path.unlink()
                    result["removed"] += 1
                    result["bytes"] += size
                else:
                    result["skipped"] += 1
        except PreparationBusy:
            result["skipped"] += 1
        except Exception as error:
            result["errors"].append(f"{path.name}: {error}")
    return result


def _clear_thumbnails(directory, root, protected, *, selected=None, cancelled=None):
    result = {"removed": 0, "bytes": 0, "skipped": 0, "errors": []}
    for path in islice(directory.iterdir(), MAX_ENTRIES):
        if cancelled is not None and cancelled.is_set():
            result["cancelled"] = True
            return result
        if selected is not None and canonical_path_key(path) not in selected:
            continue
        if not _safe_path(path, root, protected) or not owned_library_thumbnail(path):
            result["skipped"] += 1
            continue
        try:
            size = path.stat().st_size
            path.unlink()
            result["removed"] += 1
            result["bytes"] += size
        except OSError as error:
            result["errors"].append(f"{path.name}: {error}")
    return result
