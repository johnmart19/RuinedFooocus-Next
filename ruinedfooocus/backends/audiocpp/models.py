"""audio.cpp's model packages, read from its own specs, and their downloads.

Each spec (``model_specs/<family>.json`` in the release) names its packages, the
Hugging Face repository and files each downloads, its tasks and its request
options; RF lists and installs them from that data, so models audio.cpp adds come
with its next release.
"""

import shutil
import threading
from pathlib import Path

from ruinedfooocus.backends.audiocpp import runtime

# The audio.cpp tasks Create runs; their spec category.
CREATE_TASKS = ("tts",)
_OPTION_KINDS = {
    "enum": "COMBO",
    "int": "INT",
    "float": "FLOAT",
    "bool": "BOOLEAN",
    "string": "STRING",
}
# Request options RF sets itself, or that only streaming and the CLI use.
_RF_OPTIONS = {"seed", "stream_chunk_policy", "stream_frames_per_event", "phonemes"}
_DOWNLOADS = {}
_LOCK = threading.Lock()


def models_root() -> Path:
    import ruinedfooocus.app.state as shared

    return Path(shared.path_manager.model_paths["audio_cpp_path"])


def _download_source(spec, package):
    return package.get("download") or (spec.get("package_defaults") or {}).get("download") or {}


def package_directory(package) -> Path:
    return models_root() / package["target_directory"]


def _local_name(package, name):
    prefix = package.get("strip_prefix")
    relative = Path(name)
    if prefix and relative.parts[: len(Path(prefix).parts)] == Path(prefix).parts:
        relative = relative.relative_to(prefix)
    return relative


def is_installed(package) -> bool:
    directory = package_directory(package)
    return bool(package.get("files")) and all(
        (directory / _local_name(package, name)).is_file() for name in package["files"]
    )


def _downloadable(spec, package) -> bool:
    source = _download_source(spec, package)
    return (
        source.get("kind") == "huggingface_snapshot"
        and bool(source.get("repo"))
        and bool(package.get("files"))
        and package.get("format") in ("gguf", "safetensors", None)
    )


def _option(entry):
    kind = _OPTION_KINDS.get(entry.get("type"))
    if kind is None or entry.get("name") in _RF_OPTIONS:
        return None
    option = {
        "name": entry["name"],
        "label": entry["name"].replace("_", " ").capitalize(),
        "kind": kind,
        "default": entry.get("default"),
        "info": entry.get("description") or "",
        "advanced": entry["name"] not in ("voice_id", "language", "speed", "instruction"),
        "min": entry.get("min"),
        "max": entry.get("max"),
        "step": None,
        "choices": [str(value) for value in entry.get("values") or []],
        "multiline": False,
    }
    if kind == "STRING" and entry["name"] in ("instruction", "reference_text"):
        option["multiline"] = True
    return option


def catalogue(category: str | None = None) -> list[dict]:
    """Every audio.cpp model family and its downloadable packages."""
    rows = []
    for spec in runtime.specs():
        if category and spec.get("category") != category:
            continue
        packages = [
            dict(
                id=package["id"],
                name=package.get("display_name") or package["id"],
                precision=package.get("precision") or "",
                default=bool(package.get("default")),
                installed=is_installed(package),
                gated=bool(_download_source(spec, package).get("gated")),
            )
            for package in spec.get("packages", [])
            if _downloadable(spec, package)
        ]
        if not packages:
            continue
        rows.append(
            dict(
                family=spec["family"],
                name=spec.get("display_name") or spec["family"],
                description=spec.get("description") or "",
                category=spec.get("category") or "",
                tasks=list(spec.get("tasks") or []),
                languages=list(spec.get("languages") or []),
                packages=packages,
            )
        )
    rows.sort(key=lambda row: (row["category"], row["name"].lower()))
    return rows


def find_package(package_id: str):
    """(spec, package) for a package id, or (None, None)."""
    for spec in runtime.specs():
        for package in spec.get("packages", []):
            if package.get("id") == package_id:
                return spec, package
    return None, None


def installed_models(tasks=CREATE_TASKS) -> list[dict]:
    """Installed packages whose family runs one of ``tasks``."""
    result = []
    for spec in runtime.specs():
        if not set(spec.get("tasks") or []) & set(tasks):
            continue
        for package in spec.get("packages", []):
            if _downloadable(spec, package) and is_installed(package):
                result.append(
                    dict(
                        id=package["id"],
                        family=spec["family"],
                        name=package.get("display_name") or spec.get("display_name"),
                        task=next(task for task in spec["tasks"] if task in tasks),
                        path=str(package_directory(package)),
                    )
                )
    return result


def model_settings(package_id: str) -> dict | None:
    """What Create shows for an installed audio.cpp model, or None."""
    spec, package = find_package(package_id)
    if spec is None:
        return None
    options = [
        option
        for entry in (spec.get("options") or {}).get("request") or []
        if (option := _option(entry)) is not None
    ]
    voices = (spec.get("ui") or {}).get("builtin_voices") or []
    for option in options:
        if option["name"] == "voice_id" and voices and not option["choices"]:
            option["choices"] = list(voices)
    return dict(
        family=spec.get("display_name") or spec["family"],
        description=spec.get("description") or "",
        options=options,
    )


def download_status(package_id: str) -> dict:
    with _LOCK:
        return dict(_DOWNLOADS.get(package_id) or {"phase": "idle"})


def install(package_id: str, cancelled=lambda: False) -> Path:
    """Download a package's files from Hugging Face into its folder."""
    from huggingface_hub import hf_hub_download

    from ruinedfooocus.core.hub_download import _saved_token

    spec, package = find_package(package_id)
    if spec is None or not _downloadable(spec, package):
        raise ValueError(f"Unknown or unsupported audio.cpp package: {package_id}")
    source = _download_source(spec, package)
    directory = package_directory(package)
    staging = models_root() / f".staging-{package_id}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    with _LOCK:
        _DOWNLOADS[package_id] = {"phase": "downloading", "done": 0, "total": len(package["files"])}
    try:
        for index, name in enumerate(package["files"]):
            if cancelled():
                raise RuntimeError("Cancelled")
            fetched = Path(
                hf_hub_download(
                    repo_id=source["repo"],
                    filename=name,
                    revision=source.get("revision") or "main",
                    local_dir=staging,
                    token=_saved_token(),
                )
            )
            target = directory / _local_name(package, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            fetched.replace(target)
            with _LOCK:
                _DOWNLOADS[package_id]["done"] = index + 1
        with _LOCK:
            _DOWNLOADS[package_id]["phase"] = "ready"
        return directory
    except Exception as error:
        with _LOCK:
            _DOWNLOADS[package_id] = {"phase": "failed", "error": str(error)}
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def remove(package_id: str):
    spec, package = find_package(package_id)
    if spec is None:
        raise ValueError(f"Unknown audio.cpp package: {package_id}")
    for name in package.get("files") or []:
        (package_directory(package) / _local_name(package, name)).unlink(missing_ok=True)
