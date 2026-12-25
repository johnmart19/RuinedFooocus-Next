"""Process-wide synchronization across model download surfaces.

Every downloader that publishes through ``preparation_service`` (Models →
Download, Models → Popular now, Create → First model, Models → Components,
Chat, on-demand image preparation, and legacy ``load_file_from_url``) notifies
this coordinator so catalogues, Chat/Vision lists, native source receipts, and
``shared.models`` stay in sync regardless of which surface started the transfer.
"""

from collections.abc import Mapping
from pathlib import Path
import sys


def _is_under_roots(path: Path, roots) -> bool:
    for root in roots:
        try:
            if path.is_relative_to(Path(root).resolve()):
                return True
        except (OSError, ValueError):
            continue
    return False


def notify_artifact_published(destination, request=None, verified_signature=None):
    """Synchronize model inventories and caches after a verified publication."""
    try:
        installed = Path(destination).resolve()
    except (OSError, ValueError):
        return

    # Only a running application has inventories to refresh. Importing its state here
    # would parse the command line of whatever program is downloading: a build command's
    # own options ended that import, and the transfer with it.
    shared = sys.modules.get("ruinedfooocus.app.state")

    manager = getattr(shared, "path_manager", None) if shared is not None else None
    models = getattr(shared, "models", None) if shared is not None else None

    # 1. Record native source verification receipts when available so models
    #    downloaded from Popular now, Create, Components, or on-demand image
    #    preparation receive the same provenance as Models → Download.
    if request is not None and isinstance(verified_signature, Mapping) and manager is not None:
        try:
            cache_path = getattr(manager, "model_paths", {}).get("cache_path")
            if cache_path:
                from ruinedfooocus.features.models.model_identity import (
                    record_prepared_native_source,
                )

                record_prepared_native_source(installed, request, verified_signature, cache_path)
        except Exception as error:
            # The file stays installed; preparation then treats it as unverified.
            print(f"Could not record the verified source of {installed.name}: {error}")

    # 2. Refresh shared.models when the published file landed in a model folder
    #    (skipping unrelated cache files such as Chat URL embeds).
    if models is not None and hasattr(models, "update_all_models"):
        try:
            tracked_roots = []
            for folders in getattr(models, "model_dirs", {}).values():
                tracked_roots.extend(folders)
            if manager is not None and hasattr(manager, "get_model_folders"):
                for kind in (
                    "checkpoints",
                    "diffusion_models",
                    "loras",
                    "embeddings",
                    "clip",
                    "clip_vision",
                    "audio_encoders",
                    "vae",
                    "controlnet",
                    "upscalers",
                    "latent_upscalers",
                    "geometry_estimation",
                    "detection",
                    "background_removal",
                    "faceswap",
                    "model_patches",
                ):
                    try:
                        tracked_roots.extend(manager.get_model_folders(kind))
                    except Exception:
                        continue
            if tracked_roots and _is_under_roots(installed, tracked_roots):
                models.update_all_models()
        except Exception:
            pass


def _on_preparation_complete(request, destination, verified_signature):
    notify_artifact_published(destination, request=request, verified_signature=verified_signature)


def install_default_sync(service):
    """Attach the default cross-surface sync listener to a PreparationService."""
    service.add_completion_listener(_on_preparation_complete)
