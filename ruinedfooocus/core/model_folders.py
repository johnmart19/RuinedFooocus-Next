"""Ordered model roots shared by discovery, component inventory and native loaders."""

import functools
import os
from pathlib import Path
import stat

from ruinedfooocus.core.paths import APP_ROOT, ensure_app_directory

MODEL_DIRECTORIES = (
    "checkpoints",
    "diffusion_models",
    "diffusers",
    "diffusers_cache",
    "loras",
    "embeddings",
    "controlnet",
    "model_patches",
    "gligen",
    "hypernetworks",
    "geometry_estimation",
    "detection",
    "background_removal",
    "vae_approx",
    "vae",
    "faceswap",
    "upscale_models",
    "latent_upscale_models",
    "text_encoders",
    "clip_vision",
    "audio_encoders",
    "style_models",
    "photomaker",
    "llm",
    "audio_cpp",
    "vision",
    "inbox",
    "autodetect",
    "rag_embeddings",
)


# Models are kept by what they make: models/<media>/<folder>. Each media folder of a
# type is searched for that type, so a text encoder a video model brought along also
# serves an image model, without a second copy. The old flat models/<folder> stays
# searched too, for files that were there before.
MEDIA = ("images", "video", "audio", "3d")
# Folders that belong to no single media: Chat's models and RF's own bookkeeping.
NOT_BY_MEDIA = frozenset(
    ("llm", "rag_embeddings", "vision", "inbox", "autodetect", "diffusers", "diffusers_cache")
)
# Folder settings that hold no models at all.
NOT_MODELS = frozenset(("outputs", "cache", "presets", "preview", "wildcards"))
# Folders only one media uses.
ONLY_MEDIA = {"audio_cpp": ("audio",), "audio_encoders": ("audio", "video")}
# The folders each media starts with; others appear when a download needs them.
MEDIA_FOLDERS = {
    "images": (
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
    ),
    "video": (
        "diffusion_models",
        "loras",
        "text_encoders",
        "vae",
        "clip_vision",
        "upscale_models",
        "frame_interpolation",
    ),
    "audio": ("checkpoints", "diffusion_models", "loras", "text_encoders", "vae", "audio_cpp"),
    "3d": ("checkpoints", "diffusion_models", "loras", "vae", "clip_vision"),
}
# Chat's own: models/chat/<folder>.
CHAT_FOLDERS = ("llm", "vision", "rag_embeddings")
# Setting key -> folder name on disk.
SETTING_DIRECTORY = {
    "clip": "text_encoders",
    "upscalers": "upscale_models",
    "latent_upscalers": "latent_upscale_models",
}


# The folders chosen in Settings for one media, {folder: media}; None for a folder that
# several media share. PathManager keeps it current, so media_of knows any folder's media.
_CHOSEN: dict[Path, str | None] = {}
# The folders for every media, which keep media folders inside them.
_SHARED: frozenset[Path] = frozenset()


def media_names(folder) -> tuple[str, ...]:
    """The media a folder type is kept by; none for Chat's models, caches and so on."""
    folder = FOLDER_SETTINGS.get(folder, folder)
    if folder in NOT_BY_MEDIA or folder in NOT_MODELS:
        return ()
    return ONLY_MEDIA.get(SETTING_DIRECTORY.get(folder, folder), MEDIA)


def media_key(folder, media) -> str:
    """The setting with the folders chosen for one media: path_checkpoints_images."""
    return f"path_{FOLDER_SETTINGS.get(folder, folder)}_{media}"


def split_media_key(key) -> tuple[str, str] | None:
    """(folder, media) of a setting like path_checkpoints_images, else None."""
    folder, _, media = str(key).removeprefix("path_").rpartition("_")
    if not str(key).startswith("path_") or not folder or media not in media_names(folder):
        return None
    return folder, media


def chosen_for(paths, folder, resolve) -> dict[str, list]:
    """{media: folders} for each media with folders of its own, the first one for new files."""
    found = {}
    for media in media_names(folder):
        values = paths.get(media_key(folder, media))
        values = values if isinstance(values, (list, tuple)) else [values]
        roots = list(dict.fromkeys(resolve(v) for v in values if isinstance(v, str) and v))
        if roots:
            found[media] = roots
    return found


def chosen_folders(paths, resolve) -> dict:
    """{folder: media} for each folder chosen for one media, outside the app's own
    models/<media>. A folder that several media share has None."""
    found = {}
    for key in paths:
        if not (split := split_media_key(key)):
            continue
        folder, media = split
        for root in chosen_for(paths, folder, resolve).get(media, ()):
            if root != resolve(app_folder(folder, media)):
                found[root] = media if found.get(root, media) == media else None
    return found


def named_folders(paths, resolve) -> set[Path]:
    """Every folder Settings names, apart from the app's own places of that type."""
    found = set()
    for key, value in paths.items():
        if not str(key).startswith("path_"):
            continue
        split = split_media_key(key)
        folder = split[0] if split else str(key).removeprefix("path_")
        names = (SETTING_DIRECTORY.get(folder, folder), *LOCAL_ALIASES.get(folder, ()))
        own = {Path(resolve(f"../models/{name}/")) for name in names}
        if split:
            own.add(Path(resolve(app_folder(*split))))
        for item in value if isinstance(value, (list, tuple)) else [value]:
            if isinstance(item, str) and item and (root := Path(resolve(item))) not in own:
                found.add(root)
    return found


def app_folder(folder, media) -> str:
    """The app's own folder of a type and media, as the settings write it."""
    folder = FOLDER_SETTINGS.get(folder, folder)
    return f"../models/{media}/{SETTING_DIRECTORY.get(folder, folder)}/"


def remember_chosen(paths, resolve) -> None:
    global _CHOSEN, _SHARED
    _CHOSEN = {Path(root): media for root, media in chosen_folders(paths, resolve).items()}
    shared = set()
    for key, value in paths.items():
        if not str(key).startswith("path_") or split_media_key(key):
            continue
        if media_names(str(key).removeprefix("path_")):
            values = value if isinstance(value, (list, tuple)) else [value]
            shared.update(Path(resolve(v)) for v in values if isinstance(v, str) and v)
    _SHARED = frozenset(shared)


def media_of(path) -> str | None:
    """The media folder a model file is in: models/<media>/<type>/..., or <custom
    folder>/<media>/... for a folder chosen in Settings, or the media a folder was chosen
    for. None when it is in none."""
    if _CHOSEN:
        # The nearest folder counts: a chosen one may hold the app's models, or be a folder
        # for every media as well.
        for parent in Path(path).parents:
            if parent in _CHOSEN:
                return _CHOSEN[parent]
            if parent.name in MEDIA and (
                parent.parent.name == "models" or parent.parent in _SHARED
            ):
                return parent.name
    return placed_media(path)


def placed_media(path) -> str | None:
    """The media by the names of the folders alone."""
    parts = Path(path).parts
    for index, part in enumerate(parts[:-1]):
        if part in MEDIA and index > 0 and parts[index - 1] == "models":
            return part
    # A custom folder keeps its media folders directly inside it (E:/Loras/video/x).
    for part in reversed(parts[-4:-1]):
        if part in MEDIA:
            return part
    return None


# Windows refuses paths over 259 characters unless long paths are turned on
# (Settings > System > For developers, or the LongPathsEnabled policy).
WINDOWS_MAX_PATH = 259


@functools.lru_cache(maxsize=1)
def long_paths_enabled() -> bool:
    if os.name != "nt":
        return True
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem"
        ) as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def path_fits(path) -> bool:
    """Whether Windows can open this path (always, elsewhere or with long paths on)."""
    return long_paths_enabled() or len(os.path.abspath(str(path))) <= WINDOWS_MAX_PATH


def media_roots(folder, resolve) -> list:
    """models/<media>/<folder> for each media that keeps this folder."""
    return [resolve(app_folder(folder, media)) for media in media_names(folder)]


def ensure_model_root(root, *, required=False):
    """Recover known owned categories only; never create a custom mount."""
    root = Path(root)
    configured = Path(os.environ.get("RF_DATA_DIR") or APP_ROOT).expanduser()
    base = Path(os.path.abspath(configured if configured.is_absolute() else APP_ROOT / configured))
    models = base / "models"
    for media, names in MEDIA_FOLDERS.items():
        if root.parent == models / media:
            if root.name in names or required:
                return ensure_app_directory("models", media, root.name, existing_links=True)
            return root  # Made when a download needs it.
    if root.parent == models / "chat" and root.name in CHAT_FOLDERS:
        return ensure_app_directory("models", "chat", root.name, existing_links=not required)
    for name in MODEL_DIRECTORIES:
        if root == models / name:
            if (name not in NOT_BY_MEDIA or name == "inbox") and not required:
                # The old flat folder of a type kept by media (models/loras), or the old
                # inbox (models/autodetect replaces it): searched
                # when it exists, never made again.
                return root
            # Startup and recovery accept links the user placed. A captured
            # request (required) was resolved at capture, so its root equals the
            # lexical folder only if that was no link then: one now was swapped in.
            return ensure_app_directory("models", name, existing_links=not required)
    # Resolving every category folder took most of the time of this check, run
    # for each configured root at startup. Resolve the models folder once; a
    # category resolves on its own only when it is itself a link or junction.
    models_resolved = models.resolve()
    if required and models_resolved != models:
        for media in (*MEDIA_FOLDERS, "chat"):
            if root.parent == models_resolved / media:
                if root.is_dir():
                    return root
                # The request captured a resolved path. Recover a missing owned leaf
                # for an alternate spelling, with the usual reparse-point guard.
                return ensure_app_directory("models", media, root.name)
    for name in MODEL_DIRECTORIES:
        owned = models / name
        try:
            status = owned.lstat()
        except OSError:
            linked = False
        else:
            linked = stat.S_ISLNK(status.st_mode) or bool(
                getattr(status, "st_file_attributes", 0) & 0x400
            )
        if root == (owned.resolve() if linked else models_resolved / name):
            # The same folder by its resolved name: through the user's link, or a
            # long name for a short one. An existing folder is used as it is.
            if root.is_dir() or ((name not in NOT_BY_MEDIA or name == "inbox") and not required):
                return root
            return ensure_app_directory("models", name, existing_links=not required)
    if required:
        # A custom folder is never created: it may be a drive that is not connected.
        try:
            is_folder = stat.S_ISDIR(root.stat().st_mode)
        except OSError:
            is_folder = False
        if not is_folder and root.name in MEDIA and root.parent.is_dir():
            # The media folder inside one for every media: made by its first download.
            real = root.parent.resolve()
            if any(real == shared.resolve() for shared in _SHARED):
                root.mkdir(exist_ok=True)
                return root
        if not is_folder:
            raise NotADirectoryError(
                f"The model folder {root} does not exist. Create it (or connect its drive), "
                "or choose another folder in Settings > Profiles & Storage, then retry."
            )
    return root


# Keep existing profile keys and catalog download identities stable.
FOLDER_SETTINGS = {
    "text_encoders": "clip",
    "unet": "diffusion_models",
    "embedding": "embeddings",
    "t2i_adapter": "controlnet",
    "upscale_models": "upscalers",
    "latent_upscale_models": "latent_upscalers",
}
LOCAL_ALIASES = {
    "clip": ("text_encoders", "clip"),
    "diffusion_models": ("diffusion_models", "unet"),
    "embeddings": ("embeddings", "embedding"),
    "controlnet": ("controlnet", "t2i_adapter"),
}


def canonical_model_root(folder, root, resolve):
    """Use canonical local destinations without rewriting custom profile roots."""
    folder = FOLDER_SETTINGS.get(folder, folder)
    aliases = [resolve(f"../models/{name}/") for name in LOCAL_ALIASES.get(folder, ())]
    return aliases[0] if root in aliases else root


def files_once(folders):
    """(folder, path) for every file below ``folders``, each file once, by the first folder
    that holds it: a folder of the user's own is searched beside its media folders, which lie
    inside it, and every model in them was listed twice."""
    seen = set()
    for folder in folders:
        for path in Path(folder).rglob("*"):
            if not path.is_file():
                continue
            key = os.path.normcase(os.path.abspath(path))
            if key not in seen:
                seen.add(key)
                yield folder, path


def model_folders(paths, folder, resolve):
    """Preserve configured priority; pair standard local aliases without any I/O.

    Custom roots remain authoritative. In particular, a custom encoder folder
    does not silently fall back to a model in the application's local folders.
    """
    folder = FOLDER_SETTINGS.get(folder, folder)
    # A folder without a setting (one ComfyUI adds) is the app's models/<name>.
    configured = paths.get("path_" + folder, [f"../models/{folder}/"])
    configured = configured if isinstance(configured, list) else [configured]
    roots = list(dict.fromkeys(resolve(value) for value in configured if value))
    aliases = [resolve(f"../models/{name}/") for name in LOCAL_ALIASES.get(folder, ())]
    if any(root in aliases for root in roots):
        roots.extend(alias for alias in aliases if alias not in roots)
    # Each folder expands to its media folders, ahead of itself: the app's own
    # models/<type> to models/<media>/<type>, a custom folder to <folder>/<media>.
    # Custom folders keep their place and priority. Folders chosen for one media take the
    # place of the app's folder of that media.
    if folder in NOT_BY_MEDIA:
        return roots
    local = resolve(f"../models/{SETTING_DIRECTORY.get(folder, folder)}/")
    chosen = chosen_for(paths, folder, resolve)
    expanded = []
    if local not in roots:
        for own in chosen.values():
            expanded += [root for root in own if root not in roots and root not in expanded]
    for root in roots:
        if root == local:
            extra = []
            for media in media_names(folder):
                extra += chosen.get(media) or [resolve(app_folder(folder, media))]
        elif root in aliases or placed_media(Path(root) / "x"):
            extra = []
        else:
            extra = [Path(root) / m for m in media_names(folder)]
        expanded += [r for r in dict.fromkeys(extra) if r not in roots and r not in expanded]
        expanded.append(root)
    return expanded
