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

# The audio.cpp tasks Create runs, and the tasks Editor media workflows run.
CREATE_TASKS = ("tts", "music", "sfx")
EDITOR_TASKS = ("clone", "sep", "vc", "svc", "s2s", "edit", "asr")
ALL_TASKS = CREATE_TASKS + EDITOR_TASKS
VOICE_REF_TASKS = frozenset({"vc", "svc"})
PROMPT_TASKS = frozenset({"tts", "music", "sfx", "clone", "edit"})
TEXT_OUTPUT_TASKS = frozenset({"asr"})
TASK_LABELS = {
    "tts": "Text to Speech",
    "music": "Music",
    "sfx": "Sound Effects",
    "clone": "Voice Cloning",
    "sep": "Audio Separation",
    "vc": "Voice Conversion",
    "svc": "Singing Voice Conversion",
    "s2s": "Audio Enhancement",
    "edit": "Audio Editing",
    "asr": "Speech Recognition",
}
_PRIMARY_OPTIONS = frozenset(
    {
        "voice_id",
        "language",
        "speed",
        "instruction",
        "instruct",
        "lyrics",
        "tags",
        "duration_sec",
        "negative_prompt",
    }
)
_MULTILINE_OPTIONS = frozenset(
    {"instruction", "instruct", "reference_text", "lyrics", "tags", "negative_prompt"}
)
_OPTION_KINDS = {
    "enum": "COMBO",
    "int": "INT",
    "float": "FLOAT",
    "bool": "BOOLEAN",
    "string": "STRING",
}
_OPTION_PRESETS = {
    "weight_type_full": ("native", "f32", "f16", "bf16", "q8_0"),
    "weight_type_conv": ("native", "f32", "f16"),
    "weight_type_codec_q8": ("native", "f32", "f16", "q8_0"),
    "text_chunk_mode_full": ("word_budget", "tag_aware", "japanese", "endline"),
    "perf_mode_flash_attention": ("off", "flash_attention"),
    "best_of_n_language": ("auto", "en", "ja"),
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
    raw_choices = entry.get("values") or _OPTION_PRESETS.get(entry.get("preset") or "") or ()
    option = {
        "name": entry["name"],
        "label": entry["name"].replace("_", " ").capitalize(),
        "kind": kind,
        "default": entry.get("default"),
        "info": entry.get("description") or "",
        "advanced": entry["name"] not in _PRIMARY_OPTIONS,
        "min": entry.get("min"),
        "max": entry.get("max"),
        "step": None,
        "choices": [str(value) for value in raw_choices],
        "multiline": False,
    }
    if kind == "STRING" and entry["name"] in _MULTILINE_OPTIONS:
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


def parse_model_id(value: str) -> tuple[str, str | None]:
    """Split ``<package>@<task>`` into ``(package, task)``, or ``(value, None)``."""
    raw = str(value or "")
    if "@" in raw:
        package_id, task = raw.rsplit("@", 1)
        return package_id, task or None
    return raw, None


def find_package(package_id: str):
    """(spec, package) for a package id (or ``<package>@<task>``), or (None, None)."""
    clean_id, _ = parse_model_id(package_id)
    for spec in runtime.specs():
        for package in spec.get("packages", []):
            if package.get("id") == clean_id:
                return spec, package
    return None, None


def installed_models(tasks=CREATE_TASKS) -> list[dict]:
    """Installed packages registered once per supported task in ``tasks``."""
    allowed = tuple(tasks)
    result = []
    for spec in runtime.specs():
        spec_tasks = [task for task in spec.get("tasks") or [] if task in allowed]
        if not spec_tasks:
            continue
        for package in spec.get("packages", []):
            if _downloadable(spec, package) and is_installed(package):
                name = package.get("display_name") or spec.get("display_name") or spec["family"]
                description = spec.get("description") or ""
                for task in spec_tasks:
                    result.append(
                        dict(
                            id=f"{package['id']}@{task}",
                            package_id=package["id"],
                            family=spec["family"],
                            name=name,
                            description=description,
                            task=task,
                            task_label=TASK_LABELS.get(task, task),
                            path=str(package_directory(package)),
                        )
                    )
    return result


def model_settings(package_id: str) -> dict | None:
    """What Create and Editor show for an installed audio.cpp model, or None."""
    clean_id, task = parse_model_id(package_id)
    spec, _package = find_package(clean_id)
    if spec is None:
        return None
    spec_tasks = list(spec.get("tasks") or [])
    if task is None:
        task = "tts" if "tts" in spec_tasks else (spec_tasks[0] if spec_tasks else "tts")
    options = [
        option
        for entry in (spec.get("options") or {}).get("request") or []
        if (option := _option(entry)) is not None
    ]
    voices = (spec.get("ui") or {}).get("builtin_voices") or []
    for option in options:
        if option["name"] == "voice_id" and voices and not option["choices"]:
            option["choices"] = list(voices)
        elif task == "clone" and option["name"] == "reference_text":
            option["advanced"] = False
    return dict(
        family=spec.get("display_name") or spec["family"],
        description=spec.get("description") or "",
        task=task,
        task_label=TASK_LABELS.get(task, task),
        needs_prompt=task in PROMPT_TASKS,
        needs_voice_ref=task in VOICE_REF_TASKS,
        returns_text=task in TEXT_OUTPUT_TASKS,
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
