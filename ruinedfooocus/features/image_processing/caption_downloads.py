"""Whether each caption engine's model is on this PC, and what its first-use download
takes: the pinned Hugging Face repositories it loads (Transformers or Hub cache)."""

import json
import threading
from pathlib import Path

GB = 1024**3
# Files Transformers loads from a repository, besides small config and tokenizer files.
_WEIGHTS = (".safetensors", ".onnx")
_SMALL = (".json", ".txt", ".csv", ".model", ".py")
_LOCK = threading.Lock()
_FETCHING = set()


def _repositories():
    from ruinedfooocus.features.image_processing import anime_tagger, interrogate

    revisions = interrogate.REVISIONS
    blip = "Salesforce/blip-image-captioning-base"
    return {
        "florence": [
            (
                "florence-community/Florence-2-base",
                revisions["florence-community/Florence-2-base"],
                None,
            )
        ],
        "florence-large": [
            (
                "florence-community/Florence-2-large",
                revisions["florence-community/Florence-2-large"],
                None,
            )
        ],
        "brainblip": [
            (blip, revisions[blip], None),
            ("braintacles/brainblip", revisions["braintacles/brainblip"], None),
        ],
        "anime": [(anime_tagger.REPOSITORY, anime_tagger.REVISION, anime_tagger.FILES)],
    }


# CLIP Interrogator loads BLIP and OpenCLIP ViT-L/14 itself: an approximate size.
CLIP_BYTES = int(1.9 * GB)


def _cached(repository, revision, files):
    from huggingface_hub import try_to_load_from_cache

    for name in files or ("config.json",):
        found = try_to_load_from_cache(repository, name, revision=revision)
        if not isinstance(found, str):
            return False
    return True


def _sizes_file(cache_dir):
    return Path(cache_dir) / "caption-model-sizes.json"


def _known(cache_dir):
    try:
        data = json.loads(_sizes_file(cache_dir).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _repository_bytes(repository, revision, files):
    """What Transformers downloads: the weights in one format plus the small files."""
    import requests

    reply = requests.get(
        f"https://huggingface.co/api/models/{repository}/revision/{revision}",
        params={"blobs": "true"},
        timeout=20,
    )
    reply.raise_for_status()
    from ruinedfooocus.core.config_io import answer_json

    siblings = answer_json(reply, "Hugging Face").get("siblings") or []
    if files:
        return sum(s.get("size") or 0 for s in siblings if s.get("rfilename") in files)
    names = {s["rfilename"]: s.get("size") or 0 for s in siblings}
    weights = [n for n in names if n.endswith(_WEIGHTS)] or [n for n in names if n.endswith(".bin")]
    small = [n for n in names if n.endswith(_SMALL)]
    return sum(names[n] for n in (*weights, *small))


def _fill(missing, cache_dir):
    key = str(cache_dir)
    with _LOCK:
        if key in _FETCHING:
            return
        _FETCHING.add(key)

    def run():
        try:
            found = {}
            for label, (repository, revision, files) in missing.items():
                try:
                    found[label] = _repository_bytes(repository, revision, files)
                except Exception:
                    continue  # Offline or refused: try again next time.
            if found:
                with _LOCK:
                    data = _known(cache_dir) | found
                    path = _sizes_file(cache_dir)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        finally:
            with _LOCK:
                _FETCHING.discard(key)

    threading.Thread(target=run, name="rf-caption-sizes", daemon=True).start()


def caption_downloads(cache_dir, clip_cache=None, *, fetch=True):
    """{engine: {installed, bytes, vram_bytes}}; bytes is None until looked up."""
    known, missing, result = _known(cache_dir), {}, {}
    for engine, repositories in _repositories().items():
        installed = all(_cached(*repository) for repository in repositories)
        total = 0
        for repository, revision, files in repositories:
            label = f"{repository}@{revision}"
            size = known.get(label)
            if size is None:
                missing[label] = (repository, revision, files)
                total = None
            elif total is not None:
                total += size
        result[engine] = dict(
            installed=installed,
            bytes=total,
            vram_bytes=None if total is None else total + GB,
        )
    clip_ready = bool(clip_cache) and Path(clip_cache).is_dir() and any(Path(clip_cache).iterdir())
    result["clip"] = dict(installed=clip_ready, bytes=CLIP_BYTES, vram_bytes=CLIP_BYTES + 2 * GB)
    if missing and fetch:
        _fill(missing, cache_dir)
    return result
