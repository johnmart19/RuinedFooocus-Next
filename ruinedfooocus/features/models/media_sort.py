"""Sort into media folders: move files from the old flat model folders (models/loras)
into models/<media>/<folder> (models/video/loras). Files keep their names and still
load from either place; this only tidies the folders, and only when asked.
"""

import os
from pathlib import Path

from ruinedfooocus.core.file_moves import move as file_move
from ruinedfooocus.core.model_folders import (
    MEDIA,
    NOT_BY_MEDIA,
    ONLY_MEDIA,
    SETTING_DIRECTORY,
    media_of,
    path_fits,
)

# Folders that move whole: {old models/<name>: new place, relative to models/}.
WHOLE_FOLDERS = {
    "audio_cpp": "audio/audio_cpp",
    "llm": "chat/llm",
    "vision": "chat/vision",
    "rag_embeddings": "chat/rag_embeddings",
    "diffusers": "images/diffusers",
    "diffusers_cache": "../cache/diffusers",
}

# Files that describe a model (preview, Civitai info, trigger words) move with it.
# A download that still runs, or resumes later, by RF, a browser or another program.
_UNFINISHED = {".part", ".crdownload", ".download", ".tmp", ".aria2"}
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
            or name == "chat"
            or (name in NOT_BY_MEDIA and name not in WHOLE_FOLDERS)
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


# Model types that are kept by media (the folder names under models/<media>/).
MEDIA_TYPES = (
    "checkpoints",
    "diffusion_models",
    "loras",
    "embeddings",
    "text_encoders",
    "vae",
    "controlnet",
    "model_patches",
    "clip_vision",
    "upscale_models",
    "latent_upscale_models",
    "style_models",
    "photomaker",
    "gligen",
    "hypernetworks",
    "geometry_estimation",
    "detection",
    "background_removal",
    "vae_approx",
    "faceswap",
    "audio_encoders",
    "frame_interpolation",
)


def custom_folders(manager) -> list[tuple[str, Path]]:
    """(type, folder) for each folder chosen in Settings outside the app's models."""
    models = Path(manager.get_abspath("../models/")).resolve()
    found = []
    for directory in MEDIA_TYPES:
        try:
            roots = manager.get_model_folders(directory)
        except Exception:
            continue
        for root in roots:
            root = Path(root)
            if media_of(root / "x") or not root.is_dir() or root.is_symlink():
                continue
            if root.resolve().is_relative_to(models):
                continue
            if all(root != other for _, other in found):
                found.append((directory, root))
    return found


def _plan_files(folder, directory, place, moves, kept, family_of, by_template, *, repair=False):
    """Plan moving the files of one flat folder to place (a path with {media})."""
    from ruinedfooocus.features.models.model_media import file_media

    files = [
        p
        for p in folder.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and p.name.lower() != "readme.md"
        and p.suffix.lower() not in _UNFINISHED
        and p.relative_to(folder).parts[0] not in MEDIA  # Already in a media folder.
    ]
    model_files = [p for p in files if p.suffix.lower() in _MODEL_SUFFIXES]
    media_for = {}
    for path in model_files:
        family = family_of(path) if family_of else None
        media = file_media(path, family=family, template_files=by_template, read_weights=True)
        allowed = ONLY_MEDIA.get(directory)
        media_for[path] = media if not allowed or media in allowed else allowed[0]
    for path in files:
        owner = path if path in media_for else _owner_file(path, model_files)
        if repair and (
            owner is None
            or media_for[owner] == media_of(owner)
            or path.is_symlink()
            or not path.resolve().is_relative_to(folder.resolve())
        ):
            continue
        media = media_for.get(owner, "images")
        target = Path(str(place).replace("{media}", media)) / path.relative_to(folder)
        if target.exists():
            kept.append(dict(path=str(path), reason=f"{target} already exists"))
        elif not path_fits(target):
            kept.append(
                dict(
                    path=str(path),
                    reason=f"{target} is longer than Windows allows; turn on long paths "
                    "in Windows or choose a shorter models folder",
                )
            )
        else:
            move = dict(source=str(path), target=str(target), media=media, folder=False)
            if repair:
                move["repair"] = True
            moves.append(move)


def plan(manager, *, family_of=None) -> dict:
    """What Sort into media folders would move, without moving anything."""
    from ruinedfooocus.features.models.model_media import template_file_media

    try:
        by_template = template_file_media()
    except Exception:
        by_template = {}
    models = Path(manager.get_abspath("../models/"))
    moves, kept, empty = [], [], []
    for directory, folder in _flat_folders(manager):
        if not any(p.is_file() for p in folder.rglob("*")):
            empty.append(str(folder))  # An old folder left empty: removed, nothing to move.
            continue
        if directory in WHOLE_FOLDERS:
            target = Path(os.path.normpath(models / WHOLE_FOLDERS[directory]))
            media = media_of(target / "x") or ("chat" if "chat" in target.parts else "cache")
            if target.exists() and any(target.iterdir()):
                kept.append(dict(path=str(folder), reason=f"{target} is already in use"))
            else:
                moves.append(dict(source=str(folder), target=str(target), media=media, folder=True))
            continue
        place = models / "{media}" / SETTING_DIRECTORY.get(directory, directory)
        _plan_files(folder, directory, place, moves, kept, family_of, by_template)
    # Correct misplaced checkpoints with a known family in app-owned media folders.
    if family_of:
        for media in MEDIA:
            for directory in ("checkpoints", "diffusion_models"):
                folder = models / media / directory
                if (
                    folder.is_dir()
                    and not folder.is_symlink()
                    and not (models / media).is_symlink()
                ):
                    _plan_files(
                        folder,
                        directory,
                        models / "{media}" / directory,
                        moves,
                        kept,
                        family_of,
                        by_template,
                        repair=True,
                    )
    # Folders chosen in Settings keep their media folders inside them: E:/Loras/video.
    for directory, folder in custom_folders(manager):
        _plan_files(folder, directory, folder / "{media}", moves, kept, family_of, by_template)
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
        empty=empty,
        total_bytes=sum(m["bytes"] for m in moves),
        by_media={m: sum(1 for x in moves if x["media"] == m) for m in (*MEDIA, "chat")},
    )


def run(manager, *, family_of=None) -> dict:
    """Move the planned files. A file in use (Windows keeps loaded files locked) stays
    where it is and is reported; it keeps working from there."""
    planned = plan(manager, family_of=family_of)
    moved, failed = [], []
    for move in planned["moves"]:
        source, target = Path(move["source"]), Path(move["target"])
        try:
            if media_of(source) and not move.get("repair"):
                continue  # Already sorted (moved with its folder).
            if not move["folder"] and target.exists():
                raise FileExistsError(f"{target} already exists")
            target.parent.mkdir(parents=True, exist_ok=True)
            if move["folder"]:
                if target.exists():
                    target.rmdir()  # Empty: plan() checked.
            file_move(source, target)
            moved.append(move)
        except OSError as error:
            failed.append(dict(move, error=str(error)))
    # Old folders left with no files (before or after the moves) go too.
    for _directory, folder in _flat_folders(manager):
        if not any(p.is_file() for p in folder.rglob("*")):
            _remove_empty(folder)
    return dict(moved=len(moved), failed=failed, kept=planned["kept"])


def _remove_empty(folder: Path) -> None:
    """Remove a folder holding no files (only empty subfolders); keep it on any error."""
    try:
        for child in sorted(folder.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            child.rmdir()
        folder.rmdir()
    except OSError:
        pass


def enabled() -> bool:
    """Settings > Profiles & Storage > Sort models into media folders (on by default)."""
    try:
        import ruinedfooocus.app.state as shared

        return bool(shared.settings.default_settings.get("models_auto_sort", True))
    except Exception:
        return True


def apply(manager, models, *, family_of=None) -> dict:
    """Sort, then let the app see the files where they are now."""

    def family(path):
        for kind in ("checkpoints", "loras"):
            meta = models.get_models_by_path(kind, Path(path), fetch=False)
            if meta:
                return models.get_model_base(meta)
        return None

    result = run(manager, family_of=family_of or family)
    if result["moved"]:
        # Folders that moved whole (Chat's llm and vision) are named anew in the profile.
        manager.paths = manager.load_paths()
        manager.model_paths = manager.get_model_paths()
        manager.refresh_upscalers()
        models.set_folders(manager)
        models.update_all_models()
        try:
            from ruinedfooocus.features.chat.llama_models import invalidate_model_catalogue

            invalidate_model_catalogue()
        except Exception:
            pass
        print(f"Sorted {result['moved']} model files into media folders", flush=True)
    return result
