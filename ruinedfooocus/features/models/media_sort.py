"""Sort into media folders: move files from the old flat model folders (models/loras)
into models/<media>/<folder> (models/video/loras). Files keep their names and still
load from either place; this only tidies the folders, and only when asked.
"""

import os
import re
import stat
import sys
from pathlib import Path

from ruinedfooocus.core.file_moves import move as file_move
from ruinedfooocus.core.model_folders import (
    MEDIA,
    MODEL_DIRECTORIES,
    NOT_BY_MEDIA,
    ONLY_MEDIA,
    SETTING_DIRECTORY,
    app_folder,
    chosen_folders,
    chosen_for,
    media_of,
    named_folders,
    path_fits,
)


def _chosen(manager) -> dict:
    """The folders chosen in Settings for one media. Their files are where the user wants
    them: nothing in them moves."""
    return chosen_folders(manager.paths, manager.get_abspath)


def _linked(path) -> bool:
    """A link or a junction: its files are on another drive because the user put them there."""
    if path.is_symlink():
        return True
    # Path.is_junction() needs Python 3.12.
    tag = getattr(path.lstat(), "st_reparse_tag", 0) if path.exists() else 0
    return tag == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def _kept_in(folder, chosen, named):
    """Whether a file under ``folder`` is in a folder Settings names: one chosen for a media,
    or any other one inside ``folder``. Moved out of it, RF would not find it again."""
    real = folder.resolve()

    def kept(path):
        for parent in path.parents:
            if parent in chosen:
                return True
            if parent.is_relative_to(folder) and parent != folder:
                actual = real / parent.relative_to(folder)
                if parent in named or actual in named or actual in chosen:
                    return True
        return real in chosen

    return kept


def _known_types() -> set:
    """The folder names that are a type of model, also those only ComfyUI knows. Any other
    folder in models is the user's own."""
    comfy = getattr(sys.modules.get("folder_paths"), "folder_names_and_paths", {})
    return {*MODEL_DIRECTORIES, *MEDIA_TYPES, *WHOLE_FOLDERS, *comfy}


def _unused(manager, directory) -> set:
    """The media whose models/<media>/<folder> is no longer searched, because Settings
    names other folders for them."""
    resolve = manager.get_abspath
    return {
        media
        for media, roots in chosen_for(manager.paths, directory, resolve).items()
        if resolve(app_folder(directory, media)) not in roots
    }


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
    named = named_folders(manager.paths, manager.get_abspath)
    known = _known_types()
    for child in sorted(models.iterdir()):
        name = child.name
        if (
            not child.is_dir()
            or _linked(child)
            or name not in known
            or name in MEDIA
            or name == "chat"
            or (name in NOT_BY_MEDIA and name not in WHOLE_FOLDERS)
            or name in ("clip", "unet")  # Aliases of text_encoders and diffusion_models.
            or child in named
        ):
            continue
        found.append((name, child))
    for alias, canonical in (("clip", "text_encoders"), ("unet", "diffusion_models")):
        old = models / alias
        if old.is_dir() and not _linked(old) and old not in named:
            found.append((canonical, old))
    return found


# One part of a model kept in several files: "name-00001-of-00003".
_PART = re.compile(r"-\d+-of-\d+$")
# Files that a model kept in a folder of its own has beside its weights.
_ONE_MODEL = re.compile(
    r"(.*_)?config\.json|.*\.index\.json|model_index\.json|.*tokenizer.*|vocab\..*|merges\.txt"
    r"|special_tokens_map\.json|added_tokens\.json|spiece\.model"
)


def _groups(folder: Path, files: list[Path]) -> tuple[list[list[Path]], list[Path]]:
    """(files that must stay together, model files first in each; files of no model).

    A model goes with its side files, its other parts and its other formats. A subfolder
    that also holds files of no single model (config.json, a tokenizer) is one model kept
    in several files, so all of it goes together.
    """
    models = [path for path in files if path.suffix.lower() in _MODEL_SUFFIXES]
    is_model = set(models)
    names = {}  # {(folder, name): group}, by the full name and by the name without its part.
    for path in models:
        group = (path.parent, _PART.sub("", path.stem))
        names[(path.parent, path.stem)] = names[group] = group
    grouped, loose = {}, []
    for path in files:
        if path in is_model:
            group = names[(path.parent, path.stem)]
        else:
            # "hero.v2.png" belongs to hero.v2, not to hero: the longest name wins.
            parts = path.name.split(".")
            starts = (".".join(parts[:end]) for end in range(len(parts) - 1, 0, -1))
            group = next(
                (names[(path.parent, name)] for name in starts if (path.parent, name) in names),
                None,
            )
        if group is None:
            loose.append(path)
        else:
            grouped.setdefault(group, []).append(path)

    whole = set()  # The subfolders that are one model.
    for path in loose:
        if not _ONE_MODEL.fullmatch(path.name.lower()):
            continue  # A note, a picture or Windows' desktop.ini says nothing.
        for parent in path.parents:
            if parent == folder or not parent.is_relative_to(folder):
                break
            if any(model.is_relative_to(parent) for model in models):
                whole.add(parent)
                break
    whole = {one for one in whole if not any(parent in whole for parent in one.parents)}

    def inside(path):
        return next((one for one in whole if path.is_relative_to(one)), None)

    result = [members for (parent, _), members in grouped.items() if not inside(parent)]
    result += [[path for path in files if path.is_relative_to(one)] for one in sorted(whole)]
    for members in result:
        members.sort(key=lambda path: path not in is_model)
    return result, [path for path in loose if not inside(path)]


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
    own = Path(manager.get_abspath("../models/"))
    models = own.resolve()
    found = []
    chosen = _chosen(manager)
    for directory in MEDIA_TYPES:
        try:
            roots = manager.get_model_folders(directory)
        except Exception:
            continue
        for root in roots:
            root = Path(root)
            if root in chosen or media_of(root / "x") or not root.is_dir() or root.is_symlink():
                continue
            if root.parent == own or root.resolve().is_relative_to(models):
                continue
            if all(root != other for _, other in found):
                found.append((directory, root))
    return found


def _plan_files(
    folder,
    directory,
    place,
    moves,
    kept,
    family_of,
    by_template,
    *,
    repair=False,
    chosen=(),
    named=(),
    unused=(),
):
    """Plan moving the models of one flat folder to place (a path with {media}).

    Files in a chosen folder inside it stay, and so do the ones of an unused media: the
    place would not be searched, and the folder chosen for it may be on another drive.

    These are the user's files: a group moves complete or not at all, and a file that
    belongs to no model stays."""
    from ruinedfooocus.features.models.model_media import file_media

    def media_for(path):
        family = family_of(path) if family_of else None
        media = file_media(path, family=family, template_files=by_template, read_weights=True)
        allowed = ONLY_MEDIA.get(directory)
        return media if not allowed or media in allowed else allowed[0]

    stays = _kept_in(folder, chosen, named)
    files = [
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.relative_to(folder).parts[0] not in MEDIA  # Already sorted.
        and not stays(p)
    ]
    groups, _loose = _groups(folder, files)
    for group in groups:
        models = [p for p in group if p.suffix.lower() in _MODEL_SUFFIXES]
        if any(
            p.suffix.lower() in _UNFINISHED
            or p.is_symlink()
            or not p.resolve().is_relative_to(folder.resolve())
            for p in group
        ):
            continue
        found = {media_for(path) for path in models}
        if len(found) > 1:
            if not repair:
                reason = "Its files belong to different media, so they stay together here"
                kept.append(dict(path=str(models[0]), reason=reason))
            continue
        (media,) = found
        if repair and media == media_of(models[0]):
            continue
        if media in unused:
            reason = "Settings names another folder for this kind of model, so it stays here"
            kept.append(dict(path=str(models[0]), reason=reason))
            continue
        planned, blocked = [], []
        for path in group:
            target = Path(str(place).replace("{media}", media)) / path.relative_to(folder)
            if target.exists():
                blocked.append(dict(path=str(path), reason=f"{target} already exists"))
            elif not path_fits(target):
                blocked.append(
                    dict(
                        path=str(path),
                        reason=f"{target} is longer than Windows allows; turn on long paths "
                        "in Windows or choose a shorter models folder",
                    )
                )
            else:
                move = dict(source=str(path), target=str(target), media=media, folder=False)
                move["group"] = str(models[0])
                if repair:
                    move["repair"] = True
                planned.append(move)
        if blocked:
            kept.extend(blocked)
        else:
            moves.extend(planned)


def plan(manager, *, family_of=None) -> dict:
    """What Sort into media folders would move, without moving anything."""
    from ruinedfooocus.features.models.model_media import template_file_media

    try:
        by_template = template_file_media()
    except Exception:
        by_template = {}
    models = Path(manager.get_abspath("../models/"))
    moves, kept, empty = [], [], []
    chosen, named = _chosen(manager), named_folders(manager.paths, manager.get_abspath)
    for directory, folder in _flat_folders(manager):
        if not any(p.is_file() for p in folder.rglob("*")):
            empty.append(str(folder))  # An old folder left empty: removed, nothing to move.
            continue
        if directory in WHOLE_FOLDERS:
            target = Path(os.path.normpath(models / WHOLE_FOLDERS[directory]))
            media = media_of(target / "x") or ("chat" if "chat" in target.parts else "cache")
            inside = next((one for one in sorted(named) if one.is_relative_to(folder)), None)
            if inside:
                kept.append(dict(path=str(folder), reason=f"Settings names {inside}"))
            elif target.exists() and any(target.iterdir()):
                kept.append(dict(path=str(folder), reason=f"{target} is already in use"))
            else:
                moves.append(dict(source=str(folder), target=str(target), media=media, folder=True))
            continue
        place = models / "{media}" / SETTING_DIRECTORY.get(directory, directory)
        _plan_files(
            folder,
            directory,
            place,
            moves,
            kept,
            family_of,
            by_template,
            chosen=chosen,
            named=named,
            unused=_unused(manager, directory),
        )
    # Correct misplaced checkpoints with a known family in app-owned media folders.
    if family_of:
        for media in MEDIA:
            for directory in ("checkpoints", "diffusion_models"):
                folder = models / media / directory
                unused = _unused(manager, directory)
                if (
                    folder.is_dir()
                    and media not in unused
                    and not _linked(folder)
                    and not _linked(models / media)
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
                        chosen=chosen,
                        named=named,
                        unused=unused,
                    )
    # Folders chosen in Settings keep their media folders inside them: E:/Loras/video.
    for directory, folder in custom_folders(manager):
        _plan_files(
            folder,
            directory,
            folder / "{media}",
            moves,
            kept,
            family_of,
            by_template,
            chosen=chosen,
            named=named,
        )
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
    where it is and is reported, with the files that belong to it; it keeps working from
    there."""
    planned = plan(manager, family_of=family_of)
    moved, failed, stopped = [], [], set()
    for move in planned["moves"]:
        if move.get("group") in stopped:
            continue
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
            if move.get("group"):
                stopped.add(move["group"])
                _move_back([one for one in moved if one.get("group") == move["group"]], moved)
    # Old folders left with no files (before or after the moves) go too.
    for _directory, folder in _flat_folders(manager):
        if not any(p.is_file() for p in folder.rglob("*")):
            _remove_empty(folder)
    return dict(moved=len(moved), failed=failed, kept=planned["kept"])


def _move_back(group, moved):
    """Undo the moves of a group whose next file could not follow."""
    for move in group:
        source, target = Path(move["source"]), Path(move["target"])
        try:
            if not source.exists():
                source.parent.mkdir(parents=True, exist_ok=True)
                file_move(target, source)
                moved.remove(move)
        except OSError:  # It loads from its new place as well.
            pass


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
