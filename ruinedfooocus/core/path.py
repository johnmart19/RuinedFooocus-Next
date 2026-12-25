from ruinedfooocus.core.paths import (
    APP_ROOT,
    data_path,
    resource_path,
    legacy_model_path,
    ensure_app_directory,
)
from pathlib import Path
import copy
import errno
import re
from threading import RLock
from urllib.parse import unquote, urlsplit
from ruinedfooocus.core.config_io import save_json, try_save_json
from ruinedfooocus.core.model_folders import (
    FOLDER_SETTINGS,
    MEDIA_FOLDERS,
    canonical_model_root,
    chosen_for,
    media_key,
    media_names,
    media_of,
    model_folders,
    path_fits,
    remember_chosen,
    ensure_model_root,
)
from ruinedfooocus.core.model_formats import (
    NATIVE_STATE_DICT_SUFFIXES,
    NATIVE_TORCH_SUFFIXES,
    SAFETENSORS_SUFFIXES,
)

_PROFILE_RECOVERY_LOCK = RLock()


def _registered_pinned_url(info, artifact, file_key):
    original, pinned = info["url"], artifact.get("pinned_url")
    if pinned is None or pinned == original:
        return original
    valid = (
        isinstance(pinned, str)
        and type(artifact.get("bytes")) is int
        and artifact["bytes"] > 0
        and isinstance(artifact.get("sha256"), str)
        and re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"]) is not None
        and not any(ord(char) < 32 or ord(char) == 127 for char in original + pinned)
    )
    if valid:
        source, target = urlsplit(original), urlsplit(pinned)
        source_parts, target_parts = (
            unquote(source.path).split("/"),
            unquote(target.path).split("/"),
        )
        valid = (
            source.scheme == target.scheme == "https"
            and source.netloc == target.netloc == "huggingface.co"
            and not target.query
            and not target.fragment
            and len(source_parts) >= 6
            and len(target_parts) >= 6
            and source_parts[3] == target_parts[3] == "resolve"
            and source_parts[1:3] == target_parts[1:3]
            and source_parts[5:] == target_parts[5:]
            and not any(part in ("", ".", "..") for part in target_parts[1:])
            and re.fullmatch(r"[0-9a-f]{40}", target_parts[4]) is not None
        )
    if not valid:
        raise ValueError(
            f"The pinned publisher source is incompatible with the registered tuple: {file_key}"
        )
    return pinned


# Folders whose default moved: Chat's into models/chat, Diffusers bundles under
# images, their cache out of models. {setting: (old default, new default)}
MOVED_DEFAULTS = {
    "path_llm": ("../models/llm", "../models/chat/llm"),
    "path_vision": ("../models/vision", "../models/chat/vision"),
    "path_diffusers": ("../models/diffusers", "../models/images/diffusers"),
    "path_diffusers_cache": ("../models/diffusers_cache", "../cache/diffusers"),
}


def _has_files(folder) -> bool:
    folder = Path(folder)
    return folder.is_dir() and any(p.is_file() for p in folder.rglob("*"))


def rag_root() -> Path:
    """Chat's document-search encoders: models/chat/rag_embeddings, or the old
    models/rag_embeddings while its files are still there."""
    new, old = data_path("models", "chat", "rag_embeddings"), data_path("models", "rag_embeddings")
    return old if _has_files(old) and not _has_files(new) else new


# What each audio model folder is for: two engines keep their models differently.
AUDIO_FOLDERS_README = """Audio models in RuinedFooocus

audio_cpp\\
  Models run by audio.cpp (speech, voice cloning, music, speech recognition and
  the other audio.cpp tasks). Each model is a package in its own folder, as
  audio.cpp loads it: usually one GGUF that carries its tokenizer and settings
  inside, sometimes with sidecar files (tokenizers, voices, a second GGUF) that
  must stay beside it. Download and remove them in Models -> Audio -> audio.cpp;
  a model's parts (a codec, a VAD model) come with it.

checkpoints\\, diffusion_models\\, text_encoders\\, vae\\, loras\\
  Audio models run through ComfyUI workflows (for example Stable Audio or
  ACE-Step templates), split by kind as ComfyUI expects. They stay empty until
  such a model is installed.
"""


def _write_readme(path, text):
    """Leave a short explanation in a models folder, once (an edited copy stays)."""
    try:
        if not path.exists() and path.parent.is_dir():
            path.write_text(text, encoding="utf-8")
    except OSError:  # A read-only or linked folder simply has none.
        pass


class PathManager:
    DEFAULT_PATHS = {
        "path_checkpoints": ["../models/checkpoints/"],
        "path_diffusion_models": ["../models/diffusion_models/"],
        "path_diffusers": "../models/images/diffusers/",
        "path_diffusers_cache": "../cache/diffusers/",
        "path_loras": ["../models/loras/"],
        "path_embeddings": ["../models/embeddings/"],
        "path_controlnet": "../models/controlnet/",
        "path_model_patches": "../models/model_patches/",
        "path_gligen": ["../models/gligen/"],
        "path_hypernetworks": ["../models/hypernetworks/"],
        "path_geometry_estimation": "../models/geometry_estimation/",
        "path_detection": "../models/detection/",
        "path_background_removal": "../models/background_removal/",
        "path_vae_approx": "../models/vae_approx/",
        "path_vae": "../models/vae/",
        "path_preview": "../outputs/preview.jpg",
        "path_faceswap": "../models/faceswap/",
        "path_upscalers": "../models/upscale_models",
        "path_latent_upscalers": "../models/latent_upscale_models",
        "path_outputs": "../outputs/",
        "path_clip": "../models/text_encoders/",
        "path_clip_vision": "../models/clip_vision/",
        "path_audio_encoders": "../models/audio_encoders/",
        "path_style_models": "../models/style_models/",
        "path_photomaker": "../models/photomaker/",
        "path_cache": "../cache/",
        "path_llm": "../models/chat/llm",
        "path_audio_cpp": "../models/audio_cpp/",
        "path_vision": "../models/chat/vision",
        "path_inbox": "../models/autodetect",
        "path_presets": "presets",
    }

    EXTENSIONS = [*NATIVE_TORCH_SUFFIXES, *SAFETENSORS_SUFFIXES, ".gguf"]

    # Add a dictionary to store file download information
    DOWNLOADABLE_FILES = {}

    name = None
    settings_path = None

    def __init__(self):
        from ruinedfooocus.app.arguments import args

        self.name = args.settings
        self.set_settings_path(args.settings)
        self.paths = self.load_paths()
        self.model_paths = self.get_model_paths()
        self.refresh_upscalers()

        from ruinedfooocus.core.model_catalogue import load_catalogue

        entries, _ = load_catalogue()
        self.DOWNLOADABLE_FILES.update(entries)

    def set_settings_path(self, subfolder=None):
        from ruinedfooocus.core.profile_store import ensure_profile_folder, profile_name

        subfolder = profile_name(subfolder)
        self.subfolder = subfolder
        if self.subfolder in [None, "", "default"]:
            path = data_path("settings", "paths.json")
        else:
            path = data_path("settings", self.subfolder, "paths.json")
        ensure_profile_folder(subfolder)
        self.settings_path = path

    def _refresh_profile(self):
        with _PROFILE_RECOVERY_LOCK:
            if (
                self.settings_path is not None
                and hasattr(self, "_paths")
                and not getattr(self, "_recovering_profile", False)
                and not self.settings_path.exists()
            ):
                self._recovering_profile = True
                try:
                    self.paths = self.load_paths()
                    if hasattr(self, "_model_paths"):
                        self._model_paths = self.get_model_paths()
                finally:
                    self._recovering_profile = False

    @property
    def paths(self):
        self._refresh_profile()
        return self._paths

    @paths.setter
    def paths(self, values):
        self._paths = values
        remember_chosen(values, self.get_abspath)

    @property
    def model_paths(self):
        self._refresh_profile()
        self.ensure_default_storage()
        return self._model_paths

    @model_paths.setter
    def model_paths(self, values):
        self._model_paths = values

    def ensure_default_storage(self):
        """Only default owned leaves recover; custom sources remain authoritative."""
        with _PROFILE_RECOVERY_LOCK:
            self._refresh_profile()
            active = getattr(self, "_model_paths", {})
            for setting, model_key, folder in (
                ("path_outputs", "temp_outputs_path", "outputs"),
                ("path_cache", "cache_path", "cache"),
            ):
                effective = active.get(model_key, self.get_abspath(self._paths[setting]))
                owned = data_path(folder)
                if Path(effective) == owned:
                    missing = not owned.exists()
                    ensure_app_directory(folder)
                    if missing and folder == "outputs":
                        self._output_storage_generation = (
                            getattr(self, "_output_storage_generation", 0) + 1
                        )

    def ensure_model_directories(self):
        """Startup/Recheck recovery; configured custom roots remain untouched."""
        for setting, value in self.DEFAULT_PATHS.items():
            first = value[0] if isinstance(value, list) else value
            if not first.startswith("../models/"):
                continue
            category = setting.removeprefix("path_")
            for root in self.get_model_folders(category):
                ensure_model_root(canonical_model_root(category, root, self.get_abspath))
        ensure_model_root(data_path("models", "autodetect"))
        for name in ("llm", "vision"):
            ensure_app_directory("models", "chat", name, existing_links=True)
        for media, names in MEDIA_FOLDERS.items():
            for name in names:
                ensure_model_root(data_path("models", media, name))
        _write_readme(Path(data_path("models", "audio")) / "README.txt", AUDIO_FOLDERS_README)

    def load_paths(self):
        from ruinedfooocus.core.profile_store import read_object, recover_profile

        recover_profile(self.settings_path.parent)
        paths = copy.deepcopy(self.DEFAULT_PATHS)
        if self.settings_path.exists():
            paths.update(read_object(self.settings_path))
        for key in self.DEFAULT_PATHS:
            if key not in paths:
                paths[key] = self.DEFAULT_PATHS[key]
        for key, (old, new) in MOVED_DEFAULTS.items():
            paths[key] = self._moved_default(paths.get(key), old, new)
        # Fix paths
        for key in ["path_checkpoints", "path_diffusion_models", "path_loras", "path_embeddings"]:
            if key in paths and not isinstance(paths[key], list):  # Some folders should be lists
                paths[key] = [paths[key]]

        try_save_json(self.settings_path, paths)
        return paths

    def _moved_default(self, value, old, new):
        """A profile still naming an old default folder (../models/llm) gets the new one
        (../models/chat/llm), unless the old one still holds the files and the new one
        is empty: then it stays until Sort into media folders moves them."""
        values = value if isinstance(value, list) else [value]
        same = lambda a, b: str(a).replace("\\", "/").rstrip("/") == b.rstrip("/")  # noqa: E731
        if not any(same(v, old) for v in values if v):
            return value
        if _has_files(self.get_abspath(old)) and not _has_files(self.get_abspath(new)):
            return value
        moved = [new if same(v, old) else v for v in values]
        return moved if isinstance(value, list) else moved[0]

    def save_paths(self):
        paths = self.paths
        save_json(self.settings_path, paths)
        return paths

    def get_model_paths(self):
        self.ensure_model_directories()

        def model_path(value):
            # Resolution is read-only for custom roots, even when unavailable.
            if isinstance(value, list):
                return [self.get_abspath(item) for item in value]
            return self.get_abspath(value)

        clip_folders = self.get_model_folders("clip")
        if not clip_folders:
            raise ValueError("path_clip: provide at least one folder.")
        model_roots = list(
            dict.fromkeys(
                self.get_model_folders("checkpoints") + self.get_model_folders("diffusion_models")
            )
        )
        return {
            "modelfile_path": model_roots,
            "diffusers_path": model_path(self.paths["path_diffusers"]),
            "diffusers_cache_path": model_path(self.paths["path_diffusers_cache"]),
            "lorafile_path": self.get_model_folders("loras"),
            "embedding_path": self.get_model_folders("embeddings"),
            "controlnet_path": model_path(self.get_model_download_folder("controlnet")),
            "geometry_estimation_path": model_path(self.paths["path_geometry_estimation"]),
            "detection_path": model_path(self.paths["path_detection"]),
            "vae_approx_path": model_path(self.paths["path_vae_approx"]),
            "vae_path": model_path(self.paths["path_vae"]),
            "temp_outputs_path": self._writable_folder("path_outputs"),
            "temp_preview_path": self.get_abspath(self.paths["path_preview"]),
            "faceswap_path": model_path(self.paths["path_faceswap"]),
            "upscaler_path": self.get_model_folders("upscale_models"),
            "latent_upscaler_path": model_path(self.paths["path_latent_upscalers"]),
            # Older callers use this scalar as a cache/download fallback. File
            # lookup and native registration still search every configured root.
            "clip_path": model_path(self.get_model_download_folder("clip")),
            "clip_vision_path": model_path(self.paths["path_clip_vision"]),
            "style_models_path": model_path(self.paths["path_style_models"]),
            "photomaker_path": model_path(self.paths["path_photomaker"]),
            "cache_path": self._writable_folder("path_cache"),
            "llm_path": model_path(self.paths["path_llm"]),
            "audio_cpp_path": self._audio_cpp_root(),
            "inbox_path": self._autodetect_roots(),
            "preset_path": self.get_abspath_folder(
                data_path(self.paths["path_presets"]), required=True
            ),
        }

    def download_destination(self, folder, filename, media=None):
        """Where a new file goes: its media folder, or, when that path is longer than
        Windows allows (long paths off), a shorter folder of the same type."""
        target = Path(self.get_model_download_folder(folder, media=media)) / filename
        if path_fits(target):
            return target
        for root in self.get_model_folders(folder):
            candidate = Path(root) / filename
            if path_fits(candidate) and media_of(candidate) in (None, media):
                return candidate
        raise ValueError(
            f"The path for {filename} is longer than Windows allows ({len(str(target))} "
            "characters). Turn on long paths in Windows (Settings > System > For "
            "developers > Enable long paths) or choose a shorter models folder."
        )

    def _autodetect_roots(self):
        """models/autodetect: drop any model file there and RF moves it to its folder.
        The older models/inbox is watched too, for profiles that still name it."""
        configured = self.paths["path_inbox"]
        configured = configured if isinstance(configured, list) else [configured]
        roots = [self.get_abspath(value) for value in configured if value]
        owned = (self.get_abspath("../models/autodetect/"), self.get_abspath("../models/inbox/"))
        if any(root in owned for root in roots):
            roots = list(owned) + roots
        return list(dict.fromkeys(roots))

    def _audio_cpp_root(self):
        """audio.cpp keeps one folder: models/audio/audio_cpp, or the old models/audio_cpp
        while its packages are still there (until Sort into media folders moves them)."""
        configured = self.paths.get("path_audio_cpp", "../models/audio_cpp/")
        legacy = self.get_abspath("../models/audio_cpp/")
        if self.get_abspath(configured) != legacy:
            return self.get_abspath(configured)
        current = self.get_abspath("../models/audio/audio_cpp/")
        used = lambda folder: folder.is_dir() and any(folder.iterdir())  # noqa: E731
        return legacy if used(legacy) and not used(current) else current

    def get_model_folders(self, folder):
        # Resolving every root is slow on Windows and listings ask per file, so the
        # result is kept per folder setting: a changed setting gives a new key.
        import os

        paths = self.paths
        setting = paths.get("path_" + FOLDER_SETTINGS.get(folder, folder))
        chosen = [paths.get(media_key(folder, media)) for media in media_names(folder)]
        key = (folder, repr(setting), repr(chosen), os.environ.get("RF_DATA_DIR"))
        cache = self.__dict__.setdefault("_model_folders_cache", {})
        if key not in cache:
            if len(cache) > 512:
                cache.clear()
            cache[key] = model_folders(self.paths, folder, self.get_abspath)
        return list(cache[key])

    def get_model_download_folder(self, folder, media=None):
        """Where a new file of this type goes: the folder chosen for its media (images when
        the media is unknown), models/<media>/<folder> for the app's own folders, or the
        first custom folder."""
        roots = self.get_model_folders(folder)
        if not roots:
            raise ValueError(
                f"path_{FOLDER_SETTINGS.get(folder, folder)}: provide at least one folder."
            )
        chosen = chosen_for(self.paths, folder, self.get_abspath)
        default = (*media_names(folder), None)[0]
        if own := chosen.get(media or default):
            return own[0]
        if media:
            # Each folder lists its media folders ahead of itself, so the first one of
            # this media belongs to the folder with the highest priority.
            for root in roots:
                if media_of(Path(root) / "x") == media:
                    return root
        others = {root for own in chosen.values() for root in own}
        first = next((root for root in roots if root not in others), roots[0])
        return canonical_model_root(folder, first, self.get_abspath)

    def _writable_folder(self, setting):
        """The outputs or cache folder. With its drive not connected RF starts all the same,
        with its own folder until the next start; the setting stays."""
        try:
            return self.get_abspath_folder(self.paths[setting], required=True)
        except OSError as error:
            own = self.DEFAULT_PATHS[setting]
            if self.get_abspath(self.paths[setting]) == self.get_abspath(own):
                raise
            folder = self.get_abspath_folder(own, required=True)
            print(f"{self.paths[setting]} can't be used ({error}). Until RF restarts: {folder}")
            return folder

    def get_abspath_folder(self, path, required=False):
        def prepare(folder):
            directory = self.get_abspath(folder)
            if not directory.exists():
                try:
                    directory.mkdir(parents=True, exist_ok=True)
                except OSError as error:
                    if required or error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                        raise
                    # Shared model roots can be read-only. Downloads and output
                    # writes still report their own destination errors when used.
                    print(f"Directory is unavailable for writing: {directory}")
                else:
                    if directory == data_path("outputs"):
                        self._output_storage_generation = (
                            getattr(self, "_output_storage_generation", 0) + 1
                        )
            return directory

        if isinstance(path, list):
            rc = [prepare(folder) for folder in path]
        else:
            rc = prepare(path)
        return rc

    def get_abspath(self, path):
        return legacy_model_path(path)

    def refresh_upscalers(self):
        """Scan the upscaler folders again (a job may have downloaded one)."""
        self.upscaler_filenames = self.get_model_filenames(
            self.model_paths["upscaler_path"], extensions=NATIVE_STATE_DICT_SUFFIXES
        )
        return self.upscaler_filenames

    def get_model_filenames(self, folder_path, cache=None, isLora=False, *, extensions=None):
        if isinstance(folder_path, (list, tuple)):
            # Several roots (a type's media folders and its old flat folder): each name once.
            merged = []
            for folder in folder_path:
                for name in self.get_model_filenames(folder, cache, isLora, extensions=extensions):
                    if name not in merged:
                        merged.append(name)
            return merged
        folder_path = ensure_model_root(folder_path)
        if not folder_path.is_dir():
            return []
        extensions = self.EXTENSIONS if extensions is None else extensions
        filenames = []
        for path in folder_path.rglob("*"):
            if path.is_file() and path.suffix.lower() in extensions:
                if isLora:
                    txtcheck = path.with_suffix(".txt")
                    if txtcheck.exists():
                        fstats = txtcheck.stat()
                        if fstats.st_size > 0:
                            path = path.with_suffix(f"{path.suffix}")
                filenames.append(str(path.relative_to(folder_path)))
        # Return a sorted list, prepend names with 0 if they are in a folder or 1
        # if it is a plain file. This will sort folders above files in the dropdown
        return sorted(
            filenames,
            key=lambda x: (
                f"0{x.casefold()}" if not str(Path(x).parent) == "." else f"1{x.casefold()}"
            ),
        )

    def preset_folders(self):
        """Folders holding saved-settings PNGs, bundled first, user folders last."""
        return (
            resource_path("generation_presets"),
            APP_ROOT / "presets",
            data_path(self.paths["path_presets"]),
        )

    def get_presets(self):
        presets = {}
        # User presets override the bundled example without copying either file.
        for folder in self.preset_folders():
            if folder.is_dir():
                for path in folder.rglob("*.png"):
                    presets[path.relative_to(folder)] = path
        names = sorted(presets, key=lambda name: (len(name.parts) == 1, str(name).casefold()))
        return [(presets[name], name.stem) for name in names]

    def get_file_path(self, file_key, default=None, progress=None):
        """
        Get the path for a file, downloading it if it doesn't exist.
        """
        folder, separator, filename = str(file_key).partition("/")
        folder = FOLDER_SETTINGS.get(folder, folder)
        if separator:
            for directory in self.get_model_folders(folder):
                candidate = directory / filename
                if candidate.is_file():
                    return candidate
        if file_key not in self.DOWNLOADABLE_FILES and separator:
            # Older catalogs use aliases (e.g. lcm_lora) instead of folder/name.
            file_key = next(
                (
                    key
                    for key, entry in self.DOWNLOADABLE_FILES.items()
                    if entry["path"] == "path_" + folder and entry["filename"] == filename
                ),
                file_key,
            )
        if file_key not in self.DOWNLOADABLE_FILES:
            return default

        file_info = self.DOWNLOADABLE_FILES[file_key]
        # Catalog aliases (e.g. clip_l or cn_depth) share the same root lookup.
        for directory in self.get_model_folders(file_info["path"].removeprefix("path_")):
            candidate = directory / file_info["filename"]
            if candidate.is_file():
                return candidate
        folder = self.get_model_download_folder(file_info["path"].removeprefix("path_"))
        file_path = folder / file_info["filename"]

        if not file_path.exists():
            self.download_file(file_key, progress=progress, destination=file_path)
        # A split GGUF's other parts belong in the same folder.
        for part_key in file_info.get("parts") or ():
            part = self.DOWNLOADABLE_FILES.get(part_key)
            if part is not None and not (file_path.parent / part["filename"]).exists():
                self.download_file(
                    part_key, progress=progress, destination=file_path.parent / part["filename"]
                )

        return file_path

    def get_folder_file_path(self, folder, filename, default=None, progress=None):
        return self.get_file_path(f"{folder!s}/{filename!s}", default=default, progress=progress)

    def get_folder_list(self, folder):
        folder = FOLDER_SETTINGS.get(folder, folder)
        result = []
        for file in self.DOWNLOADABLE_FILES:
            if self.DOWNLOADABLE_FILES[file]["path"] == "path_" + folder:
                result.append(self.DOWNLOADABLE_FILES[file]["filename"])
        for root in self.get_model_folders(folder):
            ensure_model_root(canonical_model_root(folder, root, self.get_abspath))
            result.extend(
                str(path.relative_to(root))
                for path in root.rglob("*")
                if path.is_file() and path.suffix.lower() in self.EXTENSIONS
            )
        return sorted(set(result), key=str.casefold)

    def preparation_request(self, file_key, *, destination=None):
        """Capture catalog metadata and the destination before settings can change."""
        from ruinedfooocus.core.preparation import PreparationRequest

        info = self.DOWNLOADABLE_FILES[file_key].copy()
        from ruinedfooocus.features.models.model_registry import load_registry, RegistryError

        try:
            registry = load_registry()
        except RegistryError:
            registry = None  # Optional metadata cannot remove the original download contract.
        if registry is not None:
            annotation = registry.annotations_for(file_key, info)
            if annotation is not None:
                for field, published in (
                    ("size", annotation["artifact"]["bytes"]),
                    ("sha256", annotation["artifact"]["sha256"]),
                ):
                    explicit = info.get(field)
                    if (
                        explicit is not None
                        and published is not None
                        and (str(explicit).lower() != str(published).lower())
                    ):
                        raise ValueError(f"Conflicting {field} metadata for {file_key}")
                    if explicit is None and published is not None:
                        info[field] = published
                info["url"] = _registered_pinned_url(info, annotation["artifact"], file_key)
        if destination is None:
            folder = self.get_model_download_folder(info["path"].removeprefix("path_"))
            destination = folder / info["filename"]
        chosen = Path(destination)
        if chosen.is_file():
            # A model linked into the folder: the file itself, wherever it is.
            destination = chosen.resolve()
        # Explicit destinations may select a secondary configured root. Capture
        # that root so a queued transfer cannot revive it after it disappears.
        root = next(
            (
                root
                for root in self.get_model_folders(info["path"].removeprefix("path_"))
                if Path(destination).is_relative_to(root)
            ),
            Path(destination).parent,
        )
        if info["path"] in ("path_llm", "path_vision"):
            # Chat files follow the publisher's current Hugging Face file.
            from ruinedfooocus.features.chat.live_sources import follow_live_source

            info = follow_live_source(info, chosen)
        return PreparationRequest(
            info["url"],
            destination,
            expected_size=info.get("size"),
            sha256=info.get("sha256"),
            model_root=root,
        )

    def download_file(self, file_key, progress=None, *, destination=None):
        """Download through the shared preparation service and wait for the result."""
        from ruinedfooocus.core.preparation import preparation_service

        request = self.preparation_request(file_key, destination=destination)
        return preparation_service.submit(request, progress).result()
