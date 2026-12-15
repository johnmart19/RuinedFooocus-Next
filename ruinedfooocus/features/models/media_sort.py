"""Sort into media folders: move files from the old flat model folders (models/loras)
into models/<media>/<folder> (models/video/loras). Files keep their names and still
load from either place; this only tidies the folders, and only when asked.
"""

import shutil
from pathlib import Path

from ruinedfooocus.core.model_folders import (
    MEDIA,
    NOT_BY_MEDIA,
    ONLY_MEDIA,
    SETTING_DIRECTORY,
    media_of,
)

# Files that describe a model (preview, Civitai info, trigger words) move with it.
_MODEL_SUFFIXES = {".safetensors", ".sft", ".gguf", ".ckpt", ".pt", ".pth", ".bin", ".onnx"}


def _flat_folders(manager) -> list[tuple[str, Path]]:
    """(folder name, models/<folder>) for each old flat folder that holds files."""
    models = Path(manager.get_abspath("../models/"))
    found = []
    if not models.is_dir():
        return found
    for child in sorted(models.iterdir()):
        name = child.name
        if (
            not child.is_dir()
            or child.is_symlink()
            or name in MEDIA
            or name in NOT_BY_MEDIA
            or name in ("clip", "unet")  # Aliases of text_encoders and diffusion_models.
        ):
            continue
        found.append((name, child))
    for alias, canonical in (("clip", "text_encoders"), ("unet", "diffusion_models")):
        if (models / alias).is_dir():
            found.append((canonical, models / alias))
    return found


def _owner_file(path: Path, model_files: list[Path]) -> Path | None:
    """The model file a side file (preview, info) belongs to."""
    for model in model_files:
        if path.parent == model.parent and path.name.startswith(model.stem + "."):
            return model
    return None


def plan(manager, *, family_of=None) -> dict:
    """What Sort into media folders would move, without moving anything."""
    from ruinedfooocus.features.models.model_media import file_media, template_file_media

    try:
        by_template = template_file_media()
    except Exception:
        by_template = {}
    models = Path(manager.get_abspath("../models/"))
    moves, kept = [], []
    for directory, folder in _flat_folders(manager):
        if directory == "audio_cpp":
            target = models / "audio" / "audio_cpp"
            if any(folder.iterdir()):
                if target.exists() and any(target.iterdir()):
                    kept.append(dict(path=str(folder), reason="models/audio/audio_cpp is in use"))
                else:
                    moves.append(
                        dict(source=str(folder), target=str(target), media="audio", folder=True)
                    )
            continue
        files = [p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")]
        files = [p for p in files if p.name.lower() != "readme.md"]
        model_files = [p for p in files if p.suffix.lower() in _MODEL_SUFFIXES]
        media_for = {}
        for path in model_files:
            family = family_of(path) if family_of else None
            media = file_media(path, family=family, template_files=by_template, read_weights=True)
            allowed = ONLY_MEDIA.get(directory)
            media_for[path] = media if not allowed or media in allowed else allowed[0]
        for path in files:
            owner = path if path in media_for else _owner_file(path, model_files)
            media = media_for.get(owner, "images")
            target = models / media / SETTING_DIRECTORY.get(directory, directory)
            target = target / path.relative_to(folder)
            if target.exists():
                kept.append(dict(path=str(path), reason=f"{target} already exists"))
                continue
            moves.append(dict(source=str(path), target=str(target), media=media, folder=False))
    for move in moves:
        source = Path(move["source"])
        move["bytes"] = (
            sum(p.stat().st_size for p in source.rglob("*") if p.is_file())
            if move["folder"]
            else source.stat().st_size
        )
    return dict(
        moves=moves,
        kept=kept,
        total_bytes=sum(m["bytes"] for m in moves),
        by_media={m: sum(1 for x in moves if x["media"] == m) for m in MEDIA},
    )


def run(manager, *, family_of=None) -> dict:
    """Move the planned files. A file in use (Windows keeps loaded files locked) stays
    where it is and is reported; it keeps working from there."""
    planned = plan(manager, family_of=family_of)
    moved, failed = [], []
    for move in planned["moves"]:
        source, target = Path(move["source"]), Path(move["target"])
        try:
            if media_of(source):
                continue  # Already sorted (moved with its folder).
            target.parent.mkdir(parents=True, exist_ok=True)
            if move["folder"]:
                if target.exists():
                    target.rmdir()  # Empty: plan() checked.
            shutil.move(str(source), str(target))
            moved.append(move)
        except OSError as error:
            failed.append(dict(move, error=str(error)))
    return dict(moved=len(moved), failed=failed, kept=planned["kept"])
