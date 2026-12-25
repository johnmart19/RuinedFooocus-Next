"""The folders in Settings > Profiles & Storage: what each one is for, and changing them.

A model type is kept by media (models/images/checkpoints, models/video/checkpoints...).
``path_checkpoints`` names folders for every media, and ``path_checkpoints_images`` the
folders of one media, the first one for new files. A change only says where RF looks and
saves. Only automatic sorting moves files, inside a folder chosen for every media.
"""

import copy
import os
from pathlib import Path

from ruinedfooocus.core.model_folders import (
    LOCAL_ALIASES,
    MEDIA_FOLDERS,
    SETTING_DIRECTORY,
    app_folder,
    chosen_for,
    media_key,
    media_names,
    placed_media,
    split_media_key,
)

# Types that every media has a place for, whether or not it holds something yet.
EVERY_MEDIA = ("checkpoints", "diffusion_models", "loras", "clip", "vae")
# Settings nothing uses any more: they stay in the file, but not on the page.
HIDDEN = ("path_preview", "path_faceswap")
# Folders RF makes itself when they are not there.
MADE = (
    "path_outputs",
    "path_cache",
    "path_presets",
    "path_diffusers_cache",
    "path_inbox",
    "path_wildcards",
)
# Settings that name exactly one folder.
ONE_FOLDER = (
    "path_outputs",
    "path_cache",
    "path_presets",
    "path_diffusers",
    "path_diffusers_cache",
    "path_audio_cpp",
    "path_preview",
)


MISSING = "This folder does not exist. Create it first, or choose another one."


def _values(value) -> list[str]:
    return [str(v) for v in (value if isinstance(value, (list, tuple)) else [value]) if v]


def _line(manager, key, value, origin, media=None, path=None):
    path = Path(path or manager.get_abspath(value))
    return dict(
        key=key,
        media=media,
        value=str(value),
        path=str(path),
        # default: RF's own folder; own: chosen; inside: a media folder inside one chosen
        # for every media; old: the flat folder of earlier versions.
        origin=origin,
        exists=path.is_dir(),
    )


def _media_lines(manager, folder, configured):
    """One or more lines for each media of a model type."""
    resolve = manager.get_abspath
    directory = SETTING_DIRECTORY.get(folder, folder)
    # The app's own flat folder, by any of its names (models/clip is text_encoders).
    local = {resolve(f"../models/{n}/") for n in (directory, *LOCAL_ALIASES.get(folder, ()))}
    chosen = chosen_for(manager.paths, folder, resolve)
    names = media_names(folder)
    shown = [
        media
        for media in names
        if folder in EVERY_MEDIA
        or media in chosen
        or directory in MEDIA_FOLDERS[media]
        or resolve(app_folder(folder, media)).is_dir()
    ] or list(names[:1])
    lines = []
    for media in shown:
        key, own = media_key(folder, media), app_folder(folder, media)
        if media in chosen:
            for value in _values(manager.paths.get(key)):
                origin = "default" if resolve(value) == resolve(own) else "own"
                lines.append(_line(manager, key, value, origin, media))
            continue
        for value in configured:
            root = resolve(value)
            if root in local:
                lines.append(_line(manager, key, own, "default", media))
                break  # New files go here: folders for every media after it have their line.
            else:
                # A folder like E:/Loras/video holds no media folders of its own.
                place = root if placed_media(root / "x") else root / media
                lines.append(_line(manager, key, place, "inside", media))
    for value in configured:
        root = resolve(value)
        if root not in local:
            lines.append(_line(manager, f"path_{folder}", value, "own"))
        elif root.is_dir():
            lines.append(_line(manager, f"path_{folder}", value, "old"))
    return lines


def _single_path(manager, key, value):
    """Where a type without media folders really is (audio.cpp's old or new place)."""
    if key == "path_audio_cpp":
        return manager.model_paths["audio_cpp_path"]
    if key == "path_presets":
        from ruinedfooocus.core.paths import data_path

        return data_path(value)
    return None


def describe(manager) -> list[dict]:
    """Every folder setting with its lines, for the Settings page."""
    groups = []
    for key, default in manager.DEFAULT_PATHS.items():
        if key in HIDDEN:
            continue
        folder, value = key.removeprefix("path_"), manager.paths.get(key, default)
        by_media = bool(media_names(folder)) and folder != "audio_cpp"
        configured = _values(value)
        lines = (
            _media_lines(manager, folder, configured)
            if by_media
            else [
                _line(
                    manager,
                    key,
                    v,
                    "default" if v in _values(default) else "own",
                    path=_single_path(manager, key, v),
                )
                for v in configured
            ]
        )
        groups.append(
            dict(
                key=key,
                by_media=by_media,
                several=isinstance(value, list),
                values=configured,
                changed=value != default,
                lines=lines,
            )
        )
    return groups


def _checked(manager, key, value, known):
    """One folder as it is saved, or why it can't be used."""
    text = str(value).strip().strip('"').strip()
    if not isinstance(value, str) or not text or "\x00" in text:
        raise ValueError("Choose a folder.")
    if text in known:
        return text  # As it was: also a folder on a drive that is not connected now.
    if not Path(text).expanduser().is_absolute() and not text.replace("\\", "/").startswith("../"):
        if key in ("path_presets", "path_wildcards"):
            return text
        raise ValueError("Give the full path of the folder.")
    folder = Path(manager.get_abspath(text))
    if folder.exists() and not folder.is_dir():
        raise ValueError("This is a file, not a folder.")
    if not folder.exists() and key in MADE:
        # Made now: RF does not start with an outputs folder it cannot make.
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise ValueError(MISSING) from None
    if not folder.exists() and key not in MADE:
        raise ValueError(MISSING)
    if folder.is_dir() and not os.access(folder, os.R_OK):
        raise ValueError("RF can't read this folder.")
    return text


def sorts_new_folder(manager, before: dict, after: dict) -> bool:
    """Whether RF moves the models of a folder that is new in the settings into folders by
    media inside it (Sort models into media folders)."""
    from ruinedfooocus.features.models import media_sort

    if not media_sort.enabled():
        return False
    new = {
        Path(manager.get_abspath(value))
        for key, values in after.items()
        if str(key).startswith("path_")
        for value in _values(values)
        if value not in _values(before.get(key))
    }
    return any(folder in new for _, folder in media_sort.custom_folders(manager))


def changed_paths(manager, changes: dict) -> dict:
    """The folder settings with these changes; None brings a setting's default back.
    Raises ValueError, with nothing changed, for a folder that can't be used."""
    paths = dict(manager.paths)
    for key, value in changes.items():
        media = split_media_key(key)
        default = manager.DEFAULT_PATHS.get(key)
        if value is None or (isinstance(value, (list, tuple)) and not value and media):
            paths.pop(key, None)
            if default is not None:
                paths[key] = copy.deepcopy(default)
            continue
        if not media and default is None and key != "path_wildcards":
            raise ValueError(f"Unknown folder setting: {key}")
        known = {*_values(paths.get(key)), *_values(default)}
        if media:
            known.add(app_folder(*media))
        items = value if isinstance(value, (list, tuple)) else [value]
        if key in ONE_FOLDER and items is value:
            raise ValueError("Choose one folder.")
        if not items and key in ("path_checkpoints", "path_loras", "path_clip"):
            raise ValueError("Keep at least one folder.")
        checked = list(dict.fromkeys(_checked(manager, key, item, known) for item in items))
        if media:
            if checked == [app_folder(*media)]:
                paths.pop(key, None)
            else:
                paths[key] = checked
        else:
            paths[key] = checked if isinstance(value, (list, tuple)) else checked[0]
    return paths
