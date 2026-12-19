"""audio.cpp: install its runtime and models (Models → Audio)."""

import re
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from ruinedfooocus.server.auth import require_owner_mode

router = APIRouter(prefix="/api/v1/audio-cpp", tags=["audio.cpp"])


def _background(work):
    threading.Thread(target=work, daemon=True).start()


@router.get("", dependencies=[Depends(require_owner_mode)])
def get_audiocpp(category: str = Query("")):
    """The installed runtime, its install progress and audio.cpp's model families."""
    from ruinedfooocus.backends.audiocpp import models, runtime, server
    from ruinedfooocus.server.routes.models import _gpu_vram_bytes

    return {
        "runtime": runtime.installed(),
        "latest": runtime.latest_tag() if runtime.installed() else None,
        "install": runtime.status(),
        "backend": runtime.backend(),
        "running": server.running(),
        "gpu_vram_bytes": _gpu_vram_bytes(),
        "families": models.catalogue(category or None) if runtime.installed() else [],
    }


@router.post("/runtime/install", dependencies=[Depends(require_owner_mode)])
def install_runtime():
    """Install or update audio.cpp to its latest release (in the background)."""
    from ruinedfooocus.backends.audiocpp import runtime, server
    from ruinedfooocus.server.routes.models import start_tracked_installer

    if server.busy():
        raise HTTPException(409, "An audio.cpp job is running; update when it finishes.")
    if not runtime.claim():
        raise HTTPException(409, "audio.cpp is already being installed.")

    def work(cancelled):
        with server.exclusive(wait=True, cancelled=cancelled):
            server.stop()
            runtime.install(cancelled)

    dl_id = start_tracked_installer("audio.cpp runtime", work, runtime.status)
    return {**runtime.status(), "download_id": dl_id}


@router.post("/packages/{package_id}/install", dependencies=[Depends(require_owner_mode)])
def install_package(package_id: str):
    from ruinedfooocus.backends.audiocpp import models
    from ruinedfooocus.server.routes.models import begin_managed_download

    spec, package = models.find_package(package_id)
    if spec is None:
        raise HTTPException(404, f"Unknown audio.cpp package: {package_id}")
    if not models.claim_install(package_id):
        raise HTTPException(409, "This package is already downloading.")

    # A model's download brings the parts it needs (its text model, VAE) along.
    parts = [
        part["id"]
        for part in models.required_parts(package_id)
        if not models.is_installed(part) and models.claim_install(part["id"])
    ]

    def cancel():
        for item in (package_id, *parts):
            models.cancel_install(item)

    dl_id, report = begin_managed_download(package.get("display_name") or package_id, cancel)

    # An installed model with missing parts downloads only the parts.
    model_present = models.is_installed(package)

    def work():
        queue = ([] if model_present else [package_id]) + parts
        current = package_id
        try:
            while queue:
                current = queue.pop(0)
                models.install(current, on_progress=report)
        except Exception:  # The status carries the error.
            pass
        finally:
            # Parts that never started (an earlier file failed) are free again, and
            # so is the model's own claim when it was already there.
            for item in queue + ([package_id] if model_present else []):
                models.release_install(item)
            report(models.download_status(current))

    _background(work)
    return {"phase": "downloading", "download_id": dl_id}


@router.get("/packages/{package_id}", dependencies=[Depends(require_owner_mode)])
def package_status(package_id: str):
    from ruinedfooocus.backends.audiocpp import models

    spec, package = models.find_package(package_id)
    if spec is None:
        raise HTTPException(404, f"Unknown audio.cpp package: {package_id}")
    return {**models.download_status(package_id), "installed": models.is_installed(package)}


@router.get("/packages/{package_id}/availability", dependencies=[Depends(require_owner_mode)])
def package_availability(package_id: str):
    """Whether every file the package names exists on Hugging Face (one listing
    of its repository, kept for a while)."""
    from ruinedfooocus.backends.audiocpp import models

    try:
        missing = models.missing_files(package_id)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    except Exception as error:
        raise HTTPException(502, f"Could not reach Hugging Face: {error}") from error
    return {"available": not missing, "missing": missing}


@router.post("/packages/{package_id}/cancel", dependencies=[Depends(require_owner_mode)])
def cancel_package_install(package_id: str):
    """Stop a running download; what it fetched so far is removed."""
    from ruinedfooocus.backends.audiocpp import models

    if not models.cancel_install(package_id):
        raise HTTPException(409, "This package is not downloading.")
    return {"phase": "cancelling"}


@router.delete("/packages/{package_id}", dependencies=[Depends(require_owner_mode)])
def remove_package(package_id: str):
    from ruinedfooocus.backends.audiocpp import models, server

    if server.busy():
        raise HTTPException(409, "An audio.cpp job is running; remove the model when it finishes.")
    try:
        with server.exclusive():
            server.stop()
            models.remove(package_id)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(409, str(error)) from error
    return {"removed": package_id}


@router.post("/files", dependencies=[Depends(require_owner_mode)])
async def upload_data_file(
    model: str = Query(..., description="<package>@<task>"),
    option: str = Query(..., description="The path option the file is for"),
    file: UploadFile = File(...),
):
    """A data file an audio.cpp option reads (speaker embedding, RVC index, noise
    schedule...). Only the types that option takes are kept; media files go through
    the media upload instead. Saved in RF's upload folder, so jobs and reuse find it."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.backends.audiocpp import models
    from ruinedfooocus.integrations.media_paths import media_file_url, upload_folder

    settings = models.model_settings(model)
    target_option = next(
        (o for o in (settings or {}).get("options") or [] if o["name"] == option), None
    )
    if target_option is None or target_option.get("purpose") != "data":
        raise HTTPException(400, f"{model} has no data file option '{option}'.")
    filename = Path(file.filename or "file").name
    suffix = Path(filename).suffix.lower()
    accept = target_option["accept"]
    if suffix not in accept.split(","):
        raise HTTPException(400, f"'{option}' takes {accept} files, not {suffix or 'this file'}.")
    folder = Path(upload_folder(shared.path_manager)) / "audio-cpp"
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem).strip("._")[:60] or "file"
    target = folder / f"{uuid.uuid4().hex[:8]}-{stem}{suffix}"
    partial = target.with_name(target.name + ".part")
    size = 0
    try:
        with partial.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > models.MAX_DATA_FILE_BYTES:
                    raise HTTPException(413, "The file is larger than audio.cpp data files allow.")
                out.write(chunk)
        partial.replace(target)
        problem = models.data_file_problem(target, accept)
        if problem:
            target.unlink(missing_ok=True)
            raise HTTPException(400, problem)
    finally:
        partial.unlink(missing_ok=True)
    return {
        "filename": filename,
        "path": str(target),
        "url": media_file_url(target),
        "size": size,
    }
