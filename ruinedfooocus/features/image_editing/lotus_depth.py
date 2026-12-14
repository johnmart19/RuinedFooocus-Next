"""Local Lotus depth through the official native one-step node workflow."""

from pathlib import Path


def validate_model(path):
    from ruinedfooocus.features.models.model_architecture import inspect_model_file

    if (
        Path(path).suffix.lower() not in (".safetensors", ".sft")
        or inspect_model_file(path).get("native_class") != "LotusD"
    ):
        raise ValueError("Select an installed native LotusD safetensors checkpoint.")


def validate_vae(path):
    from ruinedfooocus.features.models.component_candidates import inspect_local_component

    if (
        Path(path).suffix.lower() not in (".safetensors", ".sft")
        or inspect_local_component("vae_sd", path).get("compatibility") != "compatible"
    ):
        raise ValueError("Select a verified compatible SD VAE for Lotus depth.")


def _roots(manager, category):
    categories = (
        ("checkpoints", "diffusion_models", "geometry_estimation")
        if category == "model"
        else ("vae",)
    )
    return tuple(
        dict.fromkeys(
            Path(root).resolve() for kind in categories for root in manager.get_model_folders(kind)
        )
    )


def selected_file(manager, name, category):
    if (
        not isinstance(name, str)
        or not name
        or Path(name).is_absolute()
        or ".." in Path(name).parts
    ):
        raise ValueError("Choose a Lotus component from its configured local folders.")
    for root in _roots(manager, category):
        path = root / name
        if path.is_file():
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError("The Lotus component moved outside its configured folder.")
            return resolved
    raise FileNotFoundError("The selected Lotus component is no longer installed.")


def _local_choices(manager, category, validate):
    choices, names = {}, set()
    for root in _roots(manager, category):
        pending, visited = [root], set()
        while pending:
            directory = pending.pop()
            try:
                resolved = directory.resolve()
                if not resolved.is_relative_to(root) or resolved in visited:
                    continue
                visited.add(resolved)
                children = sorted(directory.iterdir())
            except OSError:
                continue
            for path in children:
                if path.is_dir():
                    pending.append(path)
                elif path.is_file() and path.suffix.lower() in (".safetensors", ".sft"):
                    name = path.relative_to(root).as_posix()
                    if name in names:
                        continue
                    names.add(name)
                    try:
                        local = selected_file(manager, name, category)
                        validate(local)
                        choices[name] = str(local)
                    except (OSError, ValueError):
                        continue
    return choices


def local_models(manager):
    return _local_choices(manager, "model", validate_model)


def local_vaes(manager):
    return _local_choices(manager, "vae", validate_vae)
