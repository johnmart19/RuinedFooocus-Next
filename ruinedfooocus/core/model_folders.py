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


def media_of(path) -> str | None:
    """The media folder a model file is in: models/<media>/<type>/..., or <custom
    folder>/<media>/... for a folder chosen in Settings. None when it is in none."""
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
    folder = FOLDER_SETTINGS.get(folder, folder)
    if folder in NOT_BY_MEDIA:
        return []
    directory = SETTING_DIRECTORY.get(folder, folder)
    return [resolve(f"../models/{m}/{directory}/") for m in ONLY_MEDIA.get(directory, MEDIA)]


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
    # Custom folders keep their place and priority.
    if folder in NOT_BY_MEDIA:
        return roots
    local = resolve(f"../models/{SETTING_DIRECTORY.get(folder, folder)}/")
    media_names = ONLY_MEDIA.get(SETTING_DIRECTORY.get(folder, folder), MEDIA)
    expanded = []
    for root in roots:
        if root == local:
            extra = media_roots(folder, resolve)
        elif root in aliases or media_of(Path(root) / "x"):
            extra = []
        else:
            extra = [Path(root) / m for m in media_names]
        expanded += [r for r in extra if r not in roots and r not in expanded] + [root]
    return expanded
