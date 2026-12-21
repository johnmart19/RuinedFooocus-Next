"""Model files the app loads but lists nowhere: audio.cpp packages, chat drafters and
vision projectors, helper models, and copies hidden behind a file of the same name.
Settings > Model Library shows them, so every file on the disk is accounted for."""

import os
from pathlib import Path

SUFFIXES = {".safetensors", ".sft", ".gguf", ".ckpt", ".pt", ".pth", ".bin", ".onnx"}
# Folder setting -> the kind the library shows.
KINDS = {
    "checkpoints": "checkpoints",
    "diffusion_models": "checkpoints",
    "clip": "text_encoders",
    "controlnet": "controlnets",
    "audio_cpp": "audio_cpp",
}
SKIPPED = ("cache", "inbox", "diffusers", "diffusers_cache")


def _row(path, kind, media, **extra):
    return {
        "path": str(path),
        "name": path.name,
        "label": path.name,
        "kind": kind,
        "media": media,
        "family": None,
        "bytes": path.stat().st_size,
        "status": "ready",
        "reasons": [],
        "missing": [],
        "uses": [],
        "used_by": [],
        **extra,
    }


def whole_model(first, others=()):
    """Size fields of a model kept in several files: the total, the first file's own,
    and the other files, which go with it when it is removed."""
    first, others = Path(first), [Path(other) for other in others]
    own = first.stat().st_size
    if not others:
        return {"size_bytes": own}
    return {
        "size_bytes": own + sum(other.stat().st_size for other in others),
        "file_bytes": own,
        "parts": [str(other) for other in others],
    }


def audio_models():
    """The installed audio.cpp models, one per package, as the Models page lists them."""
    from ruinedfooocus.backends.audiocpp import models, runtime

    names = {row["package_id"]: row["name"] for row in models.installed_models(models.ALL_TASKS)}
    packages = {
        package["id"]: [
            path
            for path in models.package_files(package)
            if path.suffix.lower() in SUFFIXES and path.is_file()
        ]
        for spec in runtime.specs()
        for package in spec.get("packages", [])
        if package["id"] in names
    }
    owners = [path for files in packages.values() for path in files]
    rows = []
    for package_id, files in packages.items():
        own = [path for path in files if owners.count(path) == 1]
        if not own:
            continue
        main = max(own, key=lambda path: path.stat().st_size)
        rows.append(
            {
                "kind": "audio_cpp",
                "name": main.name,
                "display_name": names[package_id].removesuffix(" (audio.cpp)"),
                "family": None,
                "path": str(main),
                **whole_model(main, [path for path in own if path != main]),
                "preview_url": None,
                "trigger_words": [],
            }
        )
    return rows


def _chat_file(path):
    """(kind, status, reasons) of a GGUF Chat does not offer as a model."""
    from ruinedfooocus.features.chat import gguf_split
    from ruinedfooocus.features.chat.draft_models import drafter_architecture
    from ruinedfooocus.features.chat.gguf_metadata import is_projector

    if is_projector(path):
        return "projector", "ready", []
    if gguf_split.missing_parts(path):
        return "chat", "review", ["A part of this split model is missing"]
    if drafter_architecture(path):
        return "drafter", "ready", []
    return "chat", "review", ["Chat can't use this file on its own"]


def unlisted(roots, listed):
    """Rows for the files under ``roots`` ([{setting, path}]) that ``listed`` rows leave
    out, their ``parts`` included."""
    from ruinedfooocus.features.chat.gguf_metadata import chat_family
    from ruinedfooocus.features.models.model_media import file_media

    def key(path):
        return os.path.normcase(os.path.abspath(path))

    seen = {key(path) for row in listed for path in (row["path"], *row.get("parts", ()))}
    names = {(row["kind"], row["name"].casefold()): row for row in listed}
    rows = []
    for root in roots:
        setting = root["setting"]
        if setting in SKIPPED or not Path(root["path"]).is_dir():
            continue
        for path in sorted(Path(root["path"]).rglob("*")):
            if key(path) in seen or path.suffix.lower() not in SUFFIXES or not path.is_file():
                continue
            seen.add(key(path))
            if setting in ("llm", "vision"):
                if path.suffix.lower() != ".gguf":
                    continue  # A tokenizer or other companion of a chat model.
                kind, status, reasons = _chat_file(path)
                family = chat_family(path)
                rows.append(_row(path, kind, "chat", family=family, status=status, reasons=reasons))
                continue
            kind = KINDS.get(setting, setting)
            if kind == "audio_cpp":
                rows.append(_row(path, kind, "audio"))
                continue
            relative = str(path.relative_to(root["path"])).casefold()
            loaded = names.get((kind, relative)) or names.get((kind, path.name.casefold()))
            row = _row(path, kind, file_media(path))
            if loaded:
                row.update(label=loaded["label"], family=loaded["family"], shadowed=True)
                row["reasons"].append(
                    f"Not used: RF loads the copy in {Path(loaded['path']).parent}"
                )
            rows.append(row)
    return rows


def link_chat(rows, folders):
    """Fill which chat model uses which drafter and projector."""
    from ruinedfooocus.features.chat.draft_models import drafters_for
    from ruinedfooocus.features.chat.llama_vision import local_projector

    class Folders:
        def get_model_folders(self, _category):
            return folders

    helpers = {row["name"]: row for row in rows if row["kind"] in ("drafter", "projector")}
    for model in rows:
        if model["kind"] != "chat" or model["status"] != "ready":
            continue
        names = [path.name for path, _kind in drafters_for(model["path"], folders)]
        names.append(local_projector(Folders(), model["name"], model["path"]))
        for name in names:
            if name in helpers:
                model["uses"].append(name)
                helpers[name]["used_by"].append(model["name"])
    for row in helpers.values():
        if not row["used_by"]:
            row["reasons"].append("No installed chat model uses it")
