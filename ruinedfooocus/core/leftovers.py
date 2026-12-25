"""What a power cut or a killed RF left half done beside the models and the engines.

Each of these names is made by RF for a copy it had not finished, and removed by RF when
it ends in any other way. They are hidden from the model lists, so gigabytes stayed on the
drive unseen."""

import os
from pathlib import Path
import re
import shutil
import time

# Converted copies (checkpoint_tools, gpu_optimizer), Autodetect moves between drives,
# and downloads copied from a cache on another drive (preparation._publish).
_FOLDER = re.compile(r"\.(checkpoint|rf-inbox)-\w{8}")
_FILE = re.compile(r"tmp\w{8}\.part")
# Downloads and archives of engines, unpacked beside the engine that runs.
_ENGINE_FOLDER = re.compile(r"\.staging-.+-\w{8}")
# llama.cpp's were unnamed until 25 Dec 2026.
_LLAMA_FOLDER = re.compile(r"\.staging-llama-\w{8}|tmp\w{8}")
_LLAMA_ARCHIVE = re.compile(r"[0-9a-f]{64}\.part")
# An audio model that was not fetched whole: the next try goes on from it.
_AUDIO_FOLDER = re.compile(r"\.staging-.+")
DAY = 86400
KEEP_DOWNLOADS_DAYS = 14


def _newest(path) -> float:
    """When anything in a file or folder last changed."""
    moments = [path.lstat().st_mtime]
    if path.is_dir():
        moments += [one.lstat().st_mtime for one in path.rglob("*")]
    return max(moments)


def _remove(path, age, now) -> bool:
    try:
        if path.is_symlink() or now - _newest(path) < age:
            return False  # Another RF may be writing it now.
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        return True
    except OSError:  # In use.
        return False


def prune(model_roots, engine_roots=(), audio_root=None, *, llama_root=None, now=None) -> list[str]:
    """Remove unfinished copies nobody has touched for a day; returns their names."""
    now = time.time() if now is None else now
    removed = []
    seen = set()
    for root in model_roots:
        for folder, names, files in os.walk(root):
            if (key := os.path.normcase(os.path.realpath(folder))) in seen:
                names[:] = []
                continue
            seen.add(key)
            unfinished = [name for name in names if _FOLDER.fullmatch(name)]
            names[:] = [name for name in names if not name.startswith(".")]
            unfinished += [name for name in files if _FILE.fullmatch(name)]
            removed += [name for name in unfinished if _remove(Path(folder) / name, DAY, now)]
    places = [(root, _ENGINE_FOLDER, DAY) for root in engine_roots]
    if audio_root is not None:
        places.append((audio_root, _AUDIO_FOLDER, KEEP_DOWNLOADS_DAYS * DAY))
    if llama_root is not None:
        llama_root = Path(llama_root)
        places.append((llama_root / ".downloads", _LLAMA_ARCHIVE, KEEP_DOWNLOADS_DAYS * DAY))
        places += [(root, _LLAMA_FOLDER, DAY) for root in (llama_root, *llama_root.glob("*/"))]
    for root, pattern, age in places:
        try:
            entries = [entry for entry in Path(root).iterdir() if pattern.fullmatch(entry.name)]
        except OSError:
            continue
        removed += [entry.name for entry in entries if _remove(entry, age, now)]
    return removed


def prune_now(models):
    """Clean the folders this RF uses; for a background thread after the start."""
    from ruinedfooocus.backends.audiocpp import models as audio_models
    from ruinedfooocus.backends.audiocpp import runtime as audio_engine
    from ruinedfooocus.backends.sculta import runtime as sculta_engine
    from ruinedfooocus.core.native_runtime_paths import native_runtime_root
    from ruinedfooocus.core.paths import data_path

    roots = [data_path("models")]
    for folders in getattr(models, "model_dirs", {}).values():
        roots += folders if isinstance(folders, (list, tuple)) else [folders]
    removed = prune(
        roots,
        (audio_engine.root(), sculta_engine.root()),
        audio_root=audio_models.models_root(),
        llama_root=native_runtime_root("llama.cpp"),
    )
    if removed:
        print(f"Removed {len(removed)} unfinished copies an earlier run left.", flush=True)
