"""audio.cpp's model packages, read from its own specs, and their downloads.

Each spec (``model_specs/<family>.json`` in the release) names its packages, the
Hugging Face repository and files each downloads, its tasks, its request, session
and load options and its adapter slots; RF lists, installs and runs them from that
data, so models audio.cpp adds come with its next release.

What RF adds is where each task runs (Create or the Editor), what it takes and
returns, and the few facts a spec cannot express: which tasks a package variant
runs (audio.cpp decides that from the weights' own config), and which families
return video RF cannot encode yet.
"""

import re
import shutil
import threading
from pathlib import Path

from ruinedfooocus.backends.audiocpp import runtime

# Every task a spec can declare, keyed by its spec name. ``route`` is the server's
# task code (audio.cpp's task_vocabulary.cpp); ``place`` where RF runs it; ``source``
# the input media the Editor passes (``voice`` is the clip whose voice is cloned);
# ``text`` what the prompt box is for; ``output`` what the result is.
TASKS = {
    "tts": dict(label="Text to Speech", route="tts", place="create", text="prompt", output="audio"),
    "design": dict(
        label="Voice Design", route="vdes", place="create", text="prompt", output="audio"
    ),
    "music": dict(label="Music", route="gen", place="create", text="prompt", output="audio"),
    "sfx": dict(label="Sound Effects", route="gen", place="create", text="prompt", output="audio"),
    "clone": dict(
        label="Voice Cloning",
        route="clon",
        place="editor",
        source="voice",
        text="prompt",
        output="audio",
    ),
    "edit": dict(
        label="Audio Editing",
        route="gen",
        place="editor",
        source="audio",
        text="prompt",
        output="audio",
    ),
    "sep": dict(
        label="Audio Separation", route="sep", place="editor", source="audio", output="audio"
    ),
    "vc": dict(
        label="Voice Conversion",
        route="vc",
        place="editor",
        source="audio",
        voice_ref=True,
        output="audio",
    ),
    "svc": dict(
        label="Singing Voice Conversion",
        route="svc",
        place="editor",
        source="audio",
        voice_ref=True,
        output="audio",
    ),
    "s2s": dict(
        label="Audio Enhancement", route="s2s", place="editor", source="audio", output="audio"
    ),
    "asr": dict(
        label="Speech Recognition", route="asr", place="editor", source="audio", output="text"
    ),
    "align": dict(
        label="Transcript Alignment",
        route="align",
        place="editor",
        source="audio",
        text="transcript",
        output="text",
    ),
    "diar": dict(
        label="Speaker Diarization", route="diar", place="editor", source="audio", output="text"
    ),
    "vad": dict(label="Voice Activity", route="vad", place="editor", source="audio", output="text"),
    "classify": dict(
        label="Audio Classification", route="cls", place="editor", source="audio", output="text"
    ),
    "wake_word": dict(
        label="Wake Word Detection", route="wake", place="editor", source="audio", output="text"
    ),
    "turn": dict(
        label="Turn Detection", route="turn", place="editor", source="audio", output="text"
    ),
    "midi": dict(
        label="Audio to MIDI", route="midi", place="editor", source="audio", output="midi"
    ),
}
CREATE_TASKS = tuple(task for task, info in TASKS.items() if info["place"] == "create")
EDITOR_TASKS = tuple(task for task, info in TASKS.items() if info["place"] == "editor")
ALL_TASKS = tuple(TASKS)
TASK_LABELS = {task: info["label"] for task, info in TASKS.items()}
TEXT_OUTPUT_TASKS = frozenset(task for task, info in TASKS.items() if info["output"] == "text")
# Speech analysis tasks read 16 kHz mono (as do the VAD models they chunk with).
ANALYSIS_RATE = 16000
ANALYSIS_TASKS = frozenset({"asr", "align", "diar", "vad", "classify", "wake_word", "turn"})
# The tasks whose Editor source is a video's sound as well as an audio clip.
VIDEO_SOURCE_TASKS = frozenset({"asr", "diar", "vad", "classify"})

# Tasks a package variant runs, where audio.cpp restricts them by the weights' own
# config (read from each family's loader/session in the release source). The first
# matching marker in the package id wins.
VARIANT_TASKS = {
    # Base always needs reference audio (its tts and clon routes are one path).
    "qwen3_tts": (("customvoice", ("tts",)), ("voicedesign", ("design",)), ("base", ("clone",))),
    # VoiceClone requires reference audio; CustomVoice a preset speaker.
    "m5_tts": (("customvoice", ("tts",)), ("voiceclone", ("clone",))),
    # Base only clones; Instruct runs tts, clone and voice design.
    "fireredtts3": (("instruct", ("tts", "clone", "design")), ("base", ("clone",))),
}
# Packages that are parts other packages of the family load (a VAE, a text model,
# a vocoder), not models of their own: marker in the package id, by family.
COMPONENTS = {"auk": ("_vae_", "_qwen_"), "f5_tts": ("vocos",), "yue2": ("_vae_",)}
COMPONENT_NOTE = "A part this family's models load; download it together with a model."
# Families whose result is a video (raw RGB frames plus their size and frame rate)
# that RF does not encode yet; their tasks are listed but not routed.
VIDEO_OUTPUT_FAMILIES = frozenset(
    {"latentsync", "liveavatar", "soulx_flashhead", "talkinghead", "ditto"}
)
VIDEO_OUTPUT_REASON = (
    "Makes a video as raw frames that RF does not encode into a playable file yet; "
    "use audio.cpp's own CLI for it."
)
# Options RF sets itself, or that only streaming and the CLI use.
_RF_OPTIONS = {"seed", "stream_chunk_policy", "stream_frames_per_event", "phonemes"}
# Session settings that tune memory layout and kernels rather than the result; they
# are left to audio.cpp's defaults (see docs/comfyui-native-design.md).
_TECHNICAL_SESSION = re.compile(
    r"arena|context_mb|graph|exec_plan|profile|cache_dir|cache_slots|_path$|_file$|"
    r"^espeak|parity|prefill_cache|expert|mmap|read_threads|alignment$|batch_frames|"
    r"window_frames|chunk_samples|accumulation|compute$|fused|packed|cudnn|kv_cache|"
    r"weight_type$|_weight_type$|perf_mode|attention|activation"
)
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
        "reference_text",
        "style",
        "questions",
        "return_timestamps",
    }
)
_MULTILINE_OPTIONS = frozenset(
    {"instruction", "instruct", "reference_text", "lyrics", "tags", "negative_prompt", "style"}
)
_OPTION_KINDS = {
    "enum": "COMBO",
    "int": "INT",
    "float": "FLOAT",
    "bool": "BOOLEAN",
    "string": "STRING",
    # Files the server reads from its own disk: RF uploads them and passes the path.
    "path": "FILE",
    "audio_path": "FILE",
    # Lists: one entry per line.
    "string_list": "STRING",
    "path_list": "STRING",
}
_OPTION_PRESETS = {
    "weight_type_full": ("native", "f32", "f16", "bf16", "q8_0"),
    "weight_type_conv": ("native", "f32", "f16"),
    "weight_type_codec_q8": ("native", "f32", "f16", "q8_0"),
    "text_chunk_mode_full": ("word_budget", "tag_aware", "japanese", "endline"),
    "perf_mode_flash_attention": ("off", "flash_attention"),
    "best_of_n_language": ("auto", "en", "ja"),
}
# Session options that name another audio.cpp model, by the task that model runs:
# Qwen3-ASR's word timestamps need a forced aligner, VAD chunking a VAD model.
DEPENDENCY_OPTIONS = {
    "forced_aligner_path": ("align", "Forced aligner", "aligner"),
    "vad_model_path": ("vad", "Voice activity model", "VAD"),
}
NO_MODEL = "None"
# A request option whose description says it "requires <session path option>".
_REQUIRES = re.compile(r"requires (\w+_path)")
# Adapter slots: a path option and its strength, e.g. lora/lora_scale or YuE2's
# separate ar_lora and nar_lora.
_ADAPTER = re.compile(r"^(?:(?P<part>[a-z0-9]+)_)?lora$")
_DOWNLOADS = {}
_LOCK = threading.Lock()


def models_root() -> Path:
    import ruinedfooocus.app.state as shared

    return Path(shared.path_manager.model_paths["audio_cpp_path"])


def adapters_root(family: str) -> Path:
    """Where a family's audio.cpp adapters live, apart from image LoRAs."""
    return models_root() / "loras" / family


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


def package_files(package) -> list[Path]:
    """The package's files where they are installed."""
    directory = package_directory(package)
    return [directory / _local_name(package, name) for name in package.get("files") or []]


def _names_model_file(spec) -> bool:
    """Whether the family loads its folder and names the model GGUF in a session
    option (AuK, YuE2, LFM2): its components sit beside the model file."""
    return any(
        entry.get("name") == "model_gguf"
        for entry in (spec or {}).get("options", {}).get("session") or []
    )


def model_path(package, spec=None) -> Path:
    """What the server loads: the package's own GGUF when it has exactly one (a folder
    holding several precisions is ambiguous to audio.cpp), else its folder. A family
    that names its model file (``model_gguf``) gets the folder."""
    ggufs = [path for path in package_files(package) if path.suffix.lower() == ".gguf"]
    if len(ggufs) == 1 and not _names_model_file(spec):
        return ggufs[0]
    return package_directory(package)


def model_file_option(spec, package) -> dict:
    """``{"model_gguf": <file in the folder>}`` for a family that names its model file."""
    ggufs = [path for path in package_files(package) if path.suffix.lower() == ".gguf"]
    if _names_model_file(spec) and len(ggufs) == 1:
        return {"model_gguf": ggufs[0].relative_to(package_directory(package)).as_posix()}
    return {}


def is_installed(package) -> bool:
    files = package_files(package)
    return bool(files) and all(path.is_file() for path in files)


def _downloadable(spec, package) -> bool:
    source = _download_source(spec, package)
    return (
        source.get("kind") == "huggingface_snapshot"
        and bool(source.get("repo"))
        and bool(package.get("files"))
        and package.get("format") in ("gguf", "safetensors", None)
    )


def is_component(spec, package) -> bool:
    package_id = f"_{str(package.get('id') or '').lower()}_"
    return any(marker in package_id for marker in COMPONENTS.get(spec.get("family"), ()))


def package_tasks(spec, package) -> list[str]:
    """The spec tasks this package runs: its variant's, where audio.cpp restricts them."""
    if is_component(spec, package):
        return []
    tasks = [task for task in spec.get("tasks") or [] if task in TASKS]
    package_id = str(package.get("id") or "").lower()
    for marker, allowed in VARIANT_TASKS.get(spec.get("family"), ()):
        if marker in package_id:
            return [task for task in tasks if task in allowed]
    return tasks


def unrouted(spec) -> str | None:
    """Why RF does not run the family's tasks, or None."""
    if spec.get("family") in VIDEO_OUTPUT_FAMILIES:
        return VIDEO_OUTPUT_REASON
    return None


def _option(entry, scope="request"):
    kind = _OPTION_KINDS.get(entry.get("type"))
    name = entry.get("name") or ""
    if kind is None or name in _RF_OPTIONS:
        return None
    raw_choices = entry.get("values") or _OPTION_PRESETS.get(entry.get("preset") or "") or ()
    option = {
        "name": name,
        "label": name.replace("_", " ").capitalize(),
        "kind": kind,
        "scope": scope,
        "spec_type": entry.get("type"),
        "default": entry.get("default"),
        "info": entry.get("description") or "",
        "required": bool(entry.get("required")),
        "advanced": scope != "request" or not (name in _PRIMARY_OPTIONS or entry.get("required")),
        "min": entry.get("min"),
        "max": entry.get("max"),
        "step": None,
        "choices": [str(value) for value in raw_choices],
        "multiline": kind == "STRING"
        and (name in _MULTILINE_OPTIONS or entry.get("type") in ("string_list", "path_list")),
    }
    if entry.get("type") in ("string_list", "path_list"):
        option["list"] = True
        option["info"] = (option["info"] + " One entry per line.").strip()
    if kind == "FILE":
        lowered = name.lower()
        option["accept"] = (
            "audio/*"
            if entry.get("type") == "audio_path" or "audio" in lowered or "voice" in lowered
            else "video/*"
            if "video" in lowered
            else "image/*"
            if "image" in lowered
            else ""
        )
    return option


def adapter_slots(spec) -> list[dict]:
    """The spec's adapter slots: ``{name, scale, scope, part, scale_default, ...}``.
    Session slots are preferred (a change reloads the session, not the weights)."""
    options = spec.get("options") or {}
    slots = {}
    for scope in ("load", "session"):
        entries = {entry["name"]: entry for entry in options.get(scope) or []}
        for name, entry in entries.items():
            match = _ADAPTER.match(name)
            if not match or entry.get("type") not in ("path", "string"):
                continue
            scale = entries.get(f"{name}_scale") or {}
            slots[name] = dict(
                name=name,
                part=(match.group("part") or "").upper(),
                scope=scope,
                info=entry.get("description") or "",
                scale=scale.get("name"),
                scale_default=scale.get("default", 1.0),
                scale_min=scale.get("min"),
                scale_max=scale.get("max"),
            )
    return list(slots.values())


def adapters(family: str) -> list[str]:
    """Adapter files and PEFT folders installed for the family."""
    root = adapters_root(family)
    if not root.is_dir():
        return []
    found = []
    for path in sorted(root.iterdir()):
        if path.is_dir() or path.suffix.lower() in (".safetensors", ".gguf", ".pt", ".bin"):
            found.append(path.name)
    return found


def catalogue(category: str | None = None) -> list[dict]:
    """Every audio.cpp model family and its downloadable packages, with what each
    package does in RF (or why it does nothing yet) before it is downloaded."""
    rows = []
    for spec in runtime.specs():
        if category and spec.get("category") != category:
            continue
        reason = unrouted(spec)
        packages = []
        for package in spec.get("packages", []):
            if not _downloadable(spec, package):
                continue
            tasks = package_tasks(spec, package)
            packages.append(
                dict(
                    id=package["id"],
                    name=package.get("display_name") or package["id"],
                    precision=package.get("precision") or "",
                    default=bool(package.get("default")),
                    installed=is_installed(package),
                    gated=bool(_download_source(spec, package).get("gated")),
                    tasks=[] if reason else tasks,
                    uses=[] if reason else [_use(task) for task in tasks],
                    component=is_component(spec, package),
                )
            )
        if not packages:
            continue
        rows.append(
            dict(
                family=spec["family"],
                name=spec.get("display_name") or spec["family"],
                description=spec.get("description") or "",
                category=spec.get("category") or "",
                status=spec.get("status") or "",
                tasks=list(spec.get("tasks") or []),
                languages=list(spec.get("languages") or []),
                backends=[
                    tag
                    for tag in (spec.get("runtime") or {}).get("tags") or []
                    if tag in ("cpu", "cuda", "vulkan", "metal", "rocm", "hip")
                ],
                adapters=bool(adapter_slots(spec)),
                limitation=reason,
                packages=packages,
            )
        )
    rows.sort(key=lambda row: (row["category"], row["name"].lower()))
    return rows


def _use(task):
    """Where RF runs the task: its label and Create or the Editor."""
    return {"task": task, "label": TASKS[task]["label"], "place": TASKS[task]["place"]}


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
    """Installed packages registered once per task in ``tasks`` the package runs."""
    allowed = tuple(tasks)
    result = []
    for spec in runtime.specs():
        if unrouted(spec):
            continue
        for package in spec.get("packages", []):
            if not (_downloadable(spec, package) and is_installed(package)):
                continue
            name = package.get("display_name") or spec.get("display_name") or spec["family"]
            for task in package_tasks(spec, package):
                if task not in allowed:
                    continue
                result.append(
                    dict(
                        id=f"{package['id']}@{task}",
                        package_id=package["id"],
                        family=spec["family"],
                        name=name,
                        description=spec.get("description") or "",
                        task=task,
                        task_label=TASK_LABELS[task],
                        route=TASKS[task]["route"],
                        path=str(model_path(package, spec)),
                        session=model_file_option(spec, package),
                    )
                )
    return result


def default_task(spec, package) -> str:
    tasks = package_tasks(spec, package)
    for task in ("tts", "design", "music", "sfx"):
        if task in tasks:
            return task
    return tasks[0] if tasks else "tts"


def model_settings(package_id: str) -> dict | None:
    """What Create and Editor show for an audio.cpp model and task, or None."""
    clean_id, task = parse_model_id(package_id)
    spec, package = find_package(clean_id)
    if spec is None:
        return None
    if task is None:
        task = default_task(spec, package)
    info = TASKS.get(task) or TASKS["tts"]
    options = [
        option
        for entry in (spec.get("options") or {}).get("request") or []
        if (option := _option(entry)) is not None
    ]
    voices = (spec.get("ui") or {}).get("builtin_voices") or []
    for option in options:
        if option["name"] == "voice_id" and voices and not option["choices"]:
            option["choices"] = list(voices)
        # The reference transcript belongs with a reference clip: cloning only.
        if option["name"] == "reference_text" and task != "clone" and not option["required"]:
            option["advanced"] = True
    slots = adapter_slots(spec)
    adapter_names = {slot["name"] for slot in slots} | {
        slot["scale"] for slot in slots if slot["scale"]
    }
    session = [
        option
        for entry in (spec.get("options") or {}).get("session") or []
        if entry.get("name") not in adapter_names
        and not _TECHNICAL_SESSION.search(entry.get("name") or "")
        and entry.get("type") in ("enum", "int", "float", "bool")
        and (option := _option(entry, "session")) is not None
    ]
    # Models this one uses, picked from the installed ones that run their task.
    for entry in (spec.get("options") or {}).get("session") or []:
        dependency = DEPENDENCY_OPTIONS.get(entry.get("name"))
        if dependency is None:
            continue
        # Options that need it (or use it, as VAD chunking does) bring it up front.
        needed_by = [
            option["label"]
            for option in options
            if entry["name"] in _REQUIRES.findall(option.get("info") or "")
            or dependency[2] in (option.get("info") or "")
        ]
        help_text = entry.get("description") or ""
        if needed_by:
            help_text = f"Needed for: {', '.join(needed_by)}. {help_text}"
        session.insert(
            0,
            dict(
                _option({**entry, "type": "enum"}, "session"),
                label=dependency[1],
                kind="COMBO",
                default=NO_MODEL,
                choices=[NO_MODEL, *installed_for(dependency[0])],
                info=help_text.strip(),
                advanced=not needed_by,
                dependency=dependency[0],
            ),
        )
    return dict(
        family=spec.get("display_name") or spec["family"],
        family_id=spec["family"],
        description=spec.get("description") or "",
        task=task,
        task_label=info["label"],
        route=info["route"],
        source=info.get("source"),
        text=info.get("text"),
        output=info["output"],
        needs_prompt=info.get("text") is not None,
        needs_voice_ref=bool(info.get("voice_ref")),
        returns_text=info["output"] == "text",
        options=options,
        session_options=session,
        adapters=[dict(slot, files=adapters(spec["family"])) for slot in slots],
        required=[option["name"] for option in options if option["required"]],
    )


def installed_for(task: str) -> list[str]:
    """Installed package ids that run ``task`` (a dependency picker's choices)."""
    return sorted(
        {entry["package_id"] for entry in installed_models((task,)) if entry["task"] == task}
    )


def dependency_path(package_id: str) -> str:
    """The file the server loads for an installed dependency package."""
    spec, package = find_package(package_id)
    if spec is None or not is_installed(package):
        raise ValueError(f"The audio.cpp model {package_id} is not installed.")
    return str(model_path(package, spec))


def validate(package_id: str, request_options: dict, session_options=None) -> list[str]:
    """Problems with a job's audio.cpp options before it is queued."""
    settings = model_settings(package_id)
    if settings is None:
        return [f"Unknown audio.cpp model: {package_id}"]
    problems = []
    session_options = session_options or {}
    dependencies = {o["name"]: o for o in settings["session_options"] if o.get("dependency")}
    for option in settings["options"]:
        if not request_options.get(option["name"]):
            continue
        for needed in _REQUIRES.findall(option.get("info") or ""):
            chosen = session_options.get(needed)
            if needed in dependencies and (not chosen or chosen == NO_MODEL):
                problems.append(
                    f"'{option['label']}' needs a {dependencies[needed]['label'].lower()}: "
                    f"install one in Models → audio.cpp and pick it."
                )
    for name in settings["required"]:
        value = request_options.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            problems.append(f"'{name}' is required for this model.")
    known = {option["name"]: option for option in settings["options"]}
    for name, value in request_options.items():
        option = known.get(name)
        if option is None or value is None:
            continue
        if option["kind"] in ("INT", "FLOAT") and isinstance(value, (int, float)):
            if option["min"] is not None and value < option["min"]:
                problems.append(f"'{name}' must be at least {option['min']}.")
            if option["max"] is not None and value > option["max"]:
                problems.append(f"'{name}' must be at most {option['max']}.")
        if option["kind"] == "COMBO" and option["choices"] and str(value) not in option["choices"]:
            problems.append(f"'{name}' must be one of {', '.join(option['choices'])}.")
    return problems


def download_status(package_id: str) -> dict:
    with _LOCK:
        return dict(_DOWNLOADS.get(package_id) or {"phase": "idle"})


def install(package_id: str, cancelled=lambda: False) -> Path:
    """Download a package's files from Hugging Face into its folder.

    Every file is fetched into a staging folder first and moved into place only when
    all of them arrived, so a failed or cancelled download leaves nothing behind and
    never overwrites a file a sibling package already installed."""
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
    names = list(package["files"])
    with _LOCK:
        _DOWNLOADS[package_id] = {"phase": "downloading", "done": 0, "total": len(names)}
    try:
        fetched = []
        for index, name in enumerate(names):
            if cancelled():
                raise RuntimeError("Cancelled")
            target = directory / _local_name(package, name)
            if target.is_file():
                # Shared with an installed sibling (tokenizer, codec, config).
                fetched.append((None, target))
            else:
                path = hf_hub_download(
                    repo_id=source["repo"],
                    filename=name,
                    revision=source.get("revision") or "main",
                    local_dir=staging,
                    token=_saved_token(),
                )
                fetched.append((Path(path), target))
            with _LOCK:
                _DOWNLOADS[package_id]["done"] = index + 1
        if cancelled():
            raise RuntimeError("Cancelled")
        for path, target in fetched:
            if path is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
        with _LOCK:
            _DOWNLOADS[package_id]["phase"] = "ready"
        return directory
    except Exception as error:
        with _LOCK:
            _DOWNLOADS[package_id] = {"phase": "failed", "error": str(error)}
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _files_in_use(except_id: str) -> set[Path]:
    """Installed files that other installed packages also need."""
    used = set()
    for spec in runtime.specs():
        for package in spec.get("packages", []):
            if package.get("id") != except_id and is_installed(package):
                used.update(path.resolve() for path in package_files(package))
    return used


def remove(package_id: str):
    """Delete the package's files that no other installed package uses."""
    spec, package = find_package(package_id)
    if spec is None:
        raise ValueError(f"Unknown audio.cpp package: {package_id}")
    shared = _files_in_use(package["id"])
    directory = package_directory(package)
    for path in package_files(package):
        if path.resolve() not in shared:
            path.unlink(missing_ok=True)
    # Drop folders the package left empty.
    for folder in sorted({path.parent for path in package_files(package)}, reverse=True):
        while folder != directory.parent and folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
            folder = folder.parent
