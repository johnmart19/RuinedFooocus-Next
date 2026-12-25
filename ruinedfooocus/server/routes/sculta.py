"""Sculta: install its runtime and run its mesh tools on a 3D result (3D → Edit)."""

import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ruinedfooocus.server.auth import require_owner_mode

router = APIRouter(prefix="/api/v1/sculta", tags=["sculta"])


class ScultaRunRequest(BaseModel):
    action: str
    source: str
    options: dict = Field(default_factory=dict)
    # Chosen by the client, so Stop can name the run while it is still running.
    run_id: str = ""


@router.get("", dependencies=[Depends(require_owner_mode)])
def get_sculta():
    """The installed build and the install's progress."""
    from ruinedfooocus.backends.sculta import runtime

    return {
        "runtime": runtime.installed(),
        "latest": runtime.latest_tag() if runtime.installed() else None,
        "install": runtime.status(),
        "available": runtime.asset_name() is not None,
        "repository": f"https://github.com/{runtime.REPOSITORY}",
        "license": "GPL-3.0-or-later",
    }


@router.post("/runtime/install", dependencies=[Depends(require_owner_mode)])
def install_runtime():
    """Install or update Sculta to its latest release (in the background)."""
    from ruinedfooocus.backends.sculta import runtime
    from ruinedfooocus.server.routes.models import start_tracked_installer

    if not runtime.claim():
        raise HTTPException(409, "Sculta is already being installed.")

    dl_id = start_tracked_installer("Sculta runtime", runtime.install, runtime.status)
    return {**runtime.status(), "download_id": dl_id}


def _publish(path: Path, parameters: dict) -> dict:
    """Keep a result's settings with it and list it in the Library at once, as a
    generated result is."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core import media_files
    from ruinedfooocus.integrations.media_paths import media_file_url

    folder = Path(shared.path_manager.model_paths["temp_outputs_path"]).resolve()
    kind = media_files.suffix_kind(path)
    if kind == "image":
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo

        info = PngInfo()
        info.add_text("parameters", json.dumps(parameters))
        with Image.open(path) as image:
            image.load()
            image.save(path, pnginfo=info)
        metadata = {"parameters": json.dumps(parameters)}
    else:
        media_files.write_parameters(path, parameters)
        metadata = dict(media_files.mesh_info(path), media=kind)
        metadata["parameters"] = json.dumps(parameters)
    try:
        relative = path.resolve().relative_to(folder)
        metadata["file_path"] = str(relative)
        browser = shared.shared_cache.get("browser")
        if browser is not None:
            browser.add_image(path, relative, metadata, commit=True)
    except Exception as error:  # The next Library scan finds it.
        print(f"Could not add {path.name} to the Library: {error}")
    return {
        "path": str(path),
        "filename": path.name,
        "url": media_file_url(path),
        "kind": kind,
    }


def _step_poster(path: Path, source: Path, run_id: str):
    """The Library's picture of a STEP file, which the window cannot draw: Sculta's
    isometric render of the mesh it was made from. Under the export's own id, so that
    Stop ends it too; the exported file stays."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.backends.sculta import runner
    from ruinedfooocus.core import media_files
    from ruinedfooocus.core.cache_contract import configured_cache_root

    try:
        poster = media_files.model3d_poster_path(path, configured_cache_root(shared.path_manager))
        if poster is None:
            return
        rendered = runner.run(
            "render",
            source,
            {"view": "iso", "size": 512},
            run_id=run_id,
            target_for=lambda suffix: poster.with_name(poster.stem + ".render.png"),
        ).files[0]
        from PIL import Image

        poster.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(rendered) as image:
            image.convert("RGB").save(poster)
        rendered.unlink(missing_ok=True)
    except Exception as error:  # A missing picture is not a failed export.
        print(f"No picture for {path.name}: {error}")


@router.post("/run", dependencies=[Depends(require_owner_mode)])
def run_sculta(payload: ScultaRunRequest):
    """Run one Sculta tool on a mesh and save its result in the outputs folder.
    Inspect returns a report and saves nothing."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.backends.sculta import runner, runtime
    from ruinedfooocus.core.translation_manager import request_locale
    from ruinedfooocus.core.util import generate_temp_filename
    from ruinedfooocus.server.routes.media import _resolve_allowed_file

    source = _resolve_allowed_file(payload.source)
    run_id = payload.run_id or uuid.uuid4().hex
    folder = shared.path_manager.model_paths["temp_outputs_path"]

    def target_for(suffix):
        return generate_temp_filename(folder=folder, extension=suffix.lstrip("."))

    try:
        result = runner.run(
            payload.action,
            source,
            payload.options,
            run_id=run_id,
            target_for=target_for,
            locale=request_locale(),
        )
    except runner.ScultaError as error:
        raise HTTPException(error.status, str(error)) from error
    for path in result.files:
        if path.suffix.lower() in (".step", ".stp"):
            _step_poster(path, source, run_id)
    tag = (runtime.installed() or {}).get("tag")
    parameters = {
        "Prompt": "",
        "Negative": "",
        "software": "RuinedFooocus",
        "base_model_name": "Sculta",
        "sculta_action": payload.action,
        "sculta_options": payload.options,
        "sculta_version": tag,
        "source": str(source),
    }
    return {
        "run_id": run_id,
        "status": "completed",
        "text": result.text,
        "report": result.report or None,
        "images": [_publish(path, parameters) for path in result.files],
    }


@router.post("/runs/{run_id}/cancel", dependencies=[Depends(require_owner_mode)])
def cancel_sculta(run_id: str):
    from ruinedfooocus.backends.sculta import runner

    return {"cancelled": runner.cancel(run_id)}
