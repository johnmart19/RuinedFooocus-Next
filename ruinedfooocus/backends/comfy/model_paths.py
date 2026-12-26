"""Connect configured image model roots to the pinned native folder registry."""

from pathlib import Path

from ruinedfooocus.core.model_folders import model_folders


NATIVE_IMAGE_FOLDERS = {
    "checkpoints": "checkpoints",
    "diffusion_models": "diffusion_models",
    "text_encoders": "clip",
    "clip_vision": "clip_vision",
    "audio_encoders": "audio_encoders",
    "style_models": "style_models",
    "photomaker": "photomaker",
    "loras": "loras",
    "embeddings": "embeddings",
    "vae": "vae",
    "vae_approx": "vae_approx",
    "controlnet": "controlnet",
    "model_patches": "model_patches",
    "gligen": "gligen",
    "hypernetworks": "hypernetworks",
    "upscale_models": "upscalers",
    "geometry_estimation": "geometry_estimation",
    "detection": "detection",
    "background_removal": "background_removal",
}


# The folders RF handed to ComfyUI: one no longer in Settings is taken back.
_REGISTERED: dict[str, set[str]] = {}


def _register(folder_paths, native, roots):
    roots = [str(root) for root in roots]
    listed = folder_paths.folder_names_and_paths.get(native, ([], None))[0]
    for old in _REGISTERED.get(native, set()) - set(roots):
        if old in listed:
            listed.remove(old)
            # ComfyUI notices a new folder by itself, but not one that is gone.
            getattr(folder_paths, "filename_list_cache", {}).pop(native, None)
    for root in reversed(roots):
        folder_paths.add_model_folder_path(native, root, is_default=True)
    _REGISTERED[native] = set(roots)


def use_rf_folders():
    """ComfyUI's working folders inside RF's cache, so that nothing a user makes stays in
    the program's folder. Returns the output folder."""
    import folder_paths

    from ruinedfooocus.core.paths import COMFY_FOLDERS, data_path

    for kind, name in COMFY_FOLDERS.items():
        folder = data_path("cache", name)
        folder.mkdir(parents=True, exist_ok=True)
        getattr(folder_paths, f"set_{kind}_directory")(str(folder))
    return data_path("cache", COMFY_FOLDERS["output"])


def register_image_model_paths(path_manager):
    import folder_paths

    use_rf_folders()
    # Prefer profile roots, retaining native defaults and their extension rules.
    # Registration never scans, moves, creates or downloads model files.
    for native, folder in NATIVE_IMAGE_FOLDERS.items():
        _register(
            folder_paths,
            native,
            model_folders(path_manager.paths, folder, path_manager.get_abspath),
        )
    # Every other model folder ComfyUI defines (frame interpolation, and those later
    # releases add) is RF's models/<name> folder, the same as a template downloads to.
    models_dir = Path(folder_paths.models_dir).resolve()
    for native, (roots, _extensions) in list(folder_paths.folder_names_and_paths.items()):
        if native in NATIVE_IMAGE_FOLDERS or not roots:
            continue
        if not any(Path(root).resolve().is_relative_to(models_dir) for root in roots):
            continue  # Not a model folder (custom nodes, configs...).
        _register(
            folder_paths,
            native,
            model_folders(path_manager.paths, native, path_manager.get_abspath),
        )
