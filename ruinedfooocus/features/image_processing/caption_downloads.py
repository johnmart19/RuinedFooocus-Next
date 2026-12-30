"""Whether each caption engine's model is on this PC, and what its first-use download
takes: the pinned Hugging Face repositories it loads (Transformers or Hub cache). They
are downloaded before the job enters the image queue, so pictures do not wait for them."""

import json
import threading
from pathlib import Path

GB = 1024**3
_WEIGHTS = (".safetensors", ".onnx")
_NEEDED = ("config.json", "tokenizer.json")
_LOCK = threading.Lock()
_FETCHING = set()
_TRANSFER = threading.Lock()
# The download the panel shows and can stop, or None.
_ACTIVE = None


# What the engines load from their pinned revisions.
_FLORENCE_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors",
)
# BrainBLIP takes only the processor from the base model, not its 990 MB of weights.
_BLIP_FILES = (
    "config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.txt",
)
_BRAINBLIP_FILES = ("config.json", "generation_config.json", "model.safetensors")


def _repositories():
    from ruinedfooocus.features.image_processing import anime_tagger, interrogate

    def pinned(repository, files):
        return repository, interrogate.REVISIONS[repository], files

    return {
        "florence": [pinned("florence-community/Florence-2-base", _FLORENCE_FILES)],
        "florence-large": [pinned("florence-community/Florence-2-large", _FLORENCE_FILES)],
        "brainblip": [
            pinned("Salesforce/blip-image-captioning-base", _BLIP_FILES),
            pinned("braintacles/brainblip", _BRAINBLIP_FILES),
        ],
        "anime": [(anime_tagger.REPOSITORY, anime_tagger.REVISION, anime_tagger.FILES)],
    }


# CLIP Interrogator loads BLIP and OpenCLIP ViT-L/14 itself: an approximate size.
CLIP_BYTES = int(1.9 * GB)


def _is_cached(repository, revision, name):
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repository, name, revision=revision), str)


def _cached(repository, revision, files):
    """The files an engine cannot start without are here. The weights count: a download
    that was cut off leaves the small files behind."""
    needed = [n for n in files if n.endswith((*_WEIGHTS, ".csv")) or n in _NEEDED]
    return all(_is_cached(repository, revision, name) for name in needed)


def _sizes_file(cache_dir):
    return Path(cache_dir) / "caption-model-sizes.json"


def _known(cache_dir):
    try:
        data = json.loads(_sizes_file(cache_dir).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _repository_bytes(repository, revision, files):
    import requests

    reply = requests.get(
        f"https://huggingface.co/api/models/{repository}/revision/{revision}",
        params={"blobs": "true"},
        timeout=20,
    )
    reply.raise_for_status()
    from ruinedfooocus.core.config_io import answer_json

    siblings = answer_json(reply, "Hugging Face").get("siblings") or []
    return sum(s.get("size") or 0 for s in siblings if s.get("rfilename") in files)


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
            # The number of files is part of the name: another list has another size.
            label = f"{repository}@{revision}#{len(files)}"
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


def active_download():
    """{name, percent} of the caption model that is downloading, or None."""
    with _LOCK:
        if _ACTIVE is None:
            return None
        total = _ACTIVE["total"]
        percent = min(99, int(100 * _ACTIVE["received"] / total)) if total else 0
        return {"name": _ACTIVE["name"], "percent": percent}


def stop_download():
    with _LOCK:
        if _ACTIVE is None:
            return False
        _ACTIVE["cancelled"].set()
        return True


def _download(repository, revision, files):
    from ruinedfooocus.core.hub_download import _download_in_child

    global _ACTIVE
    try:
        total = _repository_bytes(repository, revision, files)
    except Exception:
        total = 0  # Without a size there is no percentage; the download still runs.
    state = {
        "name": repository.rsplit("/", 1)[-1],
        "received": 0,
        "total": total,
        "cancelled": threading.Event(),
    }

    class Bar:
        """Bytes of one file. Xet opens a second bar for the network: the larger counts."""

        def __init__(self, total=None, disable=True):
            self.n = 0

        def update(self, amount):
            self.n += amount
            with _LOCK:
                state["received"] = max(state["received"], finished + self.n)

    finished = 0
    with _LOCK:
        _ACTIVE = state
    try:
        for name in files:
            if not _is_cached(repository, revision, name):
                _download_in_child(repository, name, revision, "", Bar, state["cancelled"])
            finished = state["received"]
    finally:
        with _LOCK:
            _ACTIVE = None


def fetch_engine(engine):
    """Download what an engine still needs. Raises CancelledError after Stop."""
    repositories = _repositories().get(engine, ())
    with _TRANSFER:  # A second picture waits here, then finds the files.
        for repository in repositories:
            if not _cached(*repository):
                _download(*repository)
