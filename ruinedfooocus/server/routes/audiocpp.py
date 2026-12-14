"""audio.cpp: install its runtime and models (Models → Audio)."""

import threading

from fastapi import APIRouter, Depends, HTTPException, Query

from ruinedfooocus.server.auth import require_owner_mode

router = APIRouter(prefix="/api/v1/audio-cpp", tags=["audio.cpp"])


def _background(work):
    threading.Thread(target=work, daemon=True).start()


@router.get("", dependencies=[Depends(require_owner_mode)])
def get_audiocpp(category: str = Query("")):
    """The installed runtime, its install progress and audio.cpp's model families."""
    from ruinedfooocus.backends.audiocpp import models, runtime, server

    return {
        "runtime": runtime.installed(),
        "install": runtime.status(),
        "backend": runtime.backend(),
        "running": server.running(),
        "families": models.catalogue(category or None) if runtime.installed() else [],
    }


@router.post("/runtime/install", dependencies=[Depends(require_owner_mode)])
def install_runtime():
    """Install or update audio.cpp to its latest release (in the background)."""
    from ruinedfooocus.backends.audiocpp import runtime, server

    if runtime.status()["phase"] in ("checking", "downloading", "unpacking"):
        raise HTTPException(409, "audio.cpp is already being installed.")

    def work():
        server.stop()
        try:
            runtime.install()
        except Exception:  # The status carries the error.
            pass

    _background(work)
    return runtime.status()


@router.post("/packages/{package_id}/install", dependencies=[Depends(require_owner_mode)])
def install_package(package_id: str):
    from ruinedfooocus.backends.audiocpp import models

    spec, package = models.find_package(package_id)
    if spec is None:
        raise HTTPException(404, f"Unknown audio.cpp package: {package_id}")
    if models.download_status(package_id).get("phase") == "downloading":
        raise HTTPException(409, "This package is already downloading.")

    def work():
        try:
            models.install(package_id)
        except Exception:  # The status carries the error.
            pass

    _background(work)
    return {"phase": "downloading"}


@router.get("/packages/{package_id}", dependencies=[Depends(require_owner_mode)])
def package_status(package_id: str):
    from ruinedfooocus.backends.audiocpp import models

    spec, package = models.find_package(package_id)
    if spec is None:
        raise HTTPException(404, f"Unknown audio.cpp package: {package_id}")
    return {**models.download_status(package_id), "installed": models.is_installed(package)}


@router.delete("/packages/{package_id}", dependencies=[Depends(require_owner_mode)])
def remove_package(package_id: str):
    from ruinedfooocus.backends.audiocpp import models, server

    try:
        server.stop()
        models.remove(package_id)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    return {"removed": package_id}
