"""Authenticated local media serving and bounded file uploads."""

import asyncio
import os
from pathlib import Path
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse

from ruinedfooocus.core import media_files
from ruinedfooocus.server.auth import require_auth

router = APIRouter(prefix="/api/v1/media", tags=["media"])

MAX_UPLOAD_BYTES = 64 * 1024 * 1024
# Videos, audio and 3D models are larger; they are streamed to disk in chunks.
MAX_MEDIA_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
_MEDIA_UPLOAD_SUFFIXES = (
    media_files.VIDEO_SUFFIXES | media_files.AUDIO_SUFFIXES | media_files.MODEL_3D_SUFFIXES
)
ALLOWED_UPLOAD_EXTENSIONS = (
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp",
        ".gif",
        ".tiff",
        ".tif",
        ".avif",
        ".exr",
        ".txt",
        ".pdf",
        ".docx",
        ".md",
        ".csv",
        ".json",
    }
    | set(media_files.VIDEO_SUFFIXES)
    | set(media_files.AUDIO_SUFFIXES)
    | set(media_files.MODEL_3D_SUFFIXES)
)


def _template_media_roots() -> list[Path]:
    from ruinedfooocus.backends.comfy.template_package import media_roots

    return list(media_roots())


def _allowed_roots():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.integrations.media_paths import owner_media_paths

    roots = [
        Path(root).expanduser().resolve()
        for root in owner_media_paths(
            shared.path_manager, shared.models, shared.settings.default_settings
        )
    ]
    # Also allow editor-inputs and model-previews subtrees under configured cache
    cache = configured_cache_root(shared.path_manager)
    for extra in (
        "editor-inputs",
        "editor-sessions",
        "library-thumbnails",
        "popular",
        "catalogue-previews",
        "conversions",
    ):
        candidate = (cache / extra).resolve()
        if candidate.is_relative_to(cache) and candidate not in roots:
            roots.append(candidate)
    for folder in shared.path_manager.preset_folders():
        folder = Path(folder).resolve()
        if folder.is_dir() and folder not in roots:
            roots.append(folder)
    roots.extend(_template_media_roots())
    return roots


def _resolve_allowed_file(raw_path: str) -> Path:
    if not raw_path or "\x00" in raw_path:
        raise HTTPException(400, "Invalid file path.")
    try:
        candidate = Path(raw_path).expanduser().resolve(strict=True)
    except OSError as error:
        raise HTTPException(404, "File not found.") from error
    if not candidate.is_file():
        raise HTTPException(404, "File not found.")
    roots = _allowed_roots()
    from ruinedfooocus.features.chat.assistants import is_own_picture

    if not any(candidate.is_relative_to(root) for root in roots) and not is_own_picture(candidate):
        raise HTTPException(
            403,
            "RF can't open this file, because its folder is not one of RF's. Choose the file again.",
        )
    from ruinedfooocus.server.security_policy import guest_may_read

    if not guest_may_read(candidate):
        raise HTTPException(403, "Guests can open only the files they made or uploaded.")
    return candidate


@router.get("/waveform", dependencies=[Depends(require_auth)])
def get_waveform(path: str = Query(..., description="Absolute path inside allowed media roots")):
    """A sound file's outline, length and format for the player."""
    from ruinedfooocus.features.gallery import waveform

    resolved = _resolve_allowed_file(path)
    try:
        return waveform.of(resolved)
    except Exception as error:  # No sound, or a damaged file: the player tries it itself.
        raise HTTPException(422, "This file has no sound RF can read.") from error


@router.get("/file", dependencies=[Depends(require_auth)])
def get_media_file(
    request: Request,
    path: str = Query(..., description="Absolute path inside allowed media roots"),
    thumb: bool = Query(False),
):
    resolved = _resolve_allowed_file(path)
    if thumb and resolved.suffix.lower() in media_files.VIDEO_SUFFIXES:
        # A video's thumbnail is its first frame.
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.core.cache_contract import configured_cache_root
        from ruinedfooocus.features.gallery.thumbnails import grid_thumbnail_batch

        cache = configured_cache_root(shared.path_manager)
        poster = media_files.poster_file(resolved, cache)
        if poster is not None:
            with grid_thumbnail_batch(cache) as make_thumb:
                thumb_path = Path(make_thumb(poster))
            if thumb_path.is_file():
                return FileResponse(str(thumb_path))
    if thumb and resolved.suffix.lower() in media_files.MODEL_3D_SUFFIXES:
        # A 3D model's picture; 404 until it is made (/model-poster).
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.core.cache_contract import configured_cache_root

        poster = media_files.model3d_poster_path(
            resolved, configured_cache_root(shared.path_manager)
        )
        if poster is None or not poster.is_file():
            raise HTTPException(404, "No picture of this 3D model yet.")
        return FileResponse(str(poster))
    if thumb and resolved.suffix.lower() in {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp",
        ".tiff",
        ".tif",
        ".avif",
        ".exr",
    }:
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.core.cache_contract import configured_cache_root
        from ruinedfooocus.features.gallery.thumbnails import grid_thumbnail_batch
        from ruinedfooocus.features.image_processing.native_image_formats import (
            display_image,
            needs_preview,
        )

        cache = configured_cache_root(shared.path_manager)
        source = display_image(resolved, cache) if needs_preview(resolved) else resolved
        with grid_thumbnail_batch(cache) as make_thumb:
            thumb_path = Path(make_thumb(source))
        if thumb_path.is_file():
            return FileResponse(str(thumb_path))
    if resolved.suffix.lower() == ".exr" and request.headers.get("sec-fetch-dest") == "image":
        # No browser shows an EXR: a picture on the page gets a copy it can show. A download
        # or another program gets the file itself.
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.core.cache_contract import configured_cache_root
        from ruinedfooocus.features.image_processing.native_image_formats import display_image

        shown = display_image(resolved, configured_cache_root(shared.path_manager))
        return FileResponse(str(shown), headers={"Vary": "Sec-Fetch-Dest"})
    return FileResponse(str(resolved))


class ModelRequest(BaseModel):
    path: str


def _model_file(path: str) -> tuple[Path, Path]:
    """(the 3D file, RF's cache folder) of a request."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root

    resolved = _resolve_allowed_file(path)
    if resolved.suffix.lower() not in media_files.MODEL_3D_SUFFIXES:
        raise HTTPException(400, "This is not a 3D model.")
    return resolved, configured_cache_root(shared.path_manager)


@router.post("/model-poster", dependencies=[Depends(require_auth)])
def make_model_poster(body: ModelRequest):
    """Draw the still picture of a 3D model for its Gallery card, when there is none.
    ``made`` is false for a file the page has to draw itself (a Gaussian splat)."""
    return {"made": media_files.make_model3d_poster(*_model_file(body.path)) is not None}


@router.get("/model-view", dependencies=[Depends(require_auth)])
def model_view(path: str = Query(...)):
    """How large a 3D model is, and whether a light copy for looking at it is ready."""
    source, cache = _model_file(path)
    light = media_files.model3d_view_path(source, cache)
    ready = light is not None and light.is_file()
    return {**media_files.model3d_facts(source), "ready": ready}


@router.get("/model-view/file", dependencies=[Depends(require_auth)])
def model_view_file(path: str = Query(...)):
    """The light copy itself."""
    light = media_files.model3d_view_path(*_model_file(path))
    if light is None or not light.is_file():
        raise HTTPException(404, "There is no light copy of this 3D model yet.")
    return FileResponse(str(light), media_type="model/gltf-binary")


async def read_body(request: Request, limit: int, too_large: str) -> bytes:
    """A request's body, refused as soon as it is longer than ``limit``."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > limit:
            raise HTTPException(413, too_large)
    return bytes(data)


def _publish(target: Path, write) -> None:
    """Write a cache file whole or not at all, also with two windows open."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        write(temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


@router.post("/model-view", dependencies=[Depends(require_auth)])
async def save_model_view(request: Request, path: str = Query(...)):
    """Keep the light copy the page made of a large GLB. The file itself never changes."""
    source, cache = await asyncio.to_thread(_model_file, path)
    if source.suffix.lower() != ".glb":
        raise HTTPException(400, "Light copies are kept only for GLB files.")
    data = await read_body(request, MAX_UPLOAD_BYTES, "This light copy is too large.")
    if data[:4] != b"glTF" or int.from_bytes(data[8:12], "little") != len(data):
        raise HTTPException(400, "This is not a whole GLB file.")
    target = media_files.model3d_view_path(source, cache)
    if target is None:
        raise HTTPException(404, "File not found.")
    await asyncio.to_thread(_publish, target, lambda temporary: temporary.write_bytes(data))
    return {"saved": True}


class PosterRequest(BaseModel):
    path: str
    # A data URL (image/webp or image/png) rendered by the window's 3D viewer.
    image: str = Field(max_length=4 * 1024 * 1024)


@router.post("/poster", dependencies=[Depends(require_auth)])
def save_model_poster(body: PosterRequest):
    """Keep the still picture the window rendered of a 3D model, for Gallery cards."""
    import base64
    import io

    from PIL import Image

    resolved, cache = _model_file(body.path)
    header, _, data = body.image.partition(",")
    if header not in ("data:image/webp;base64", "data:image/png;base64"):
        raise HTTPException(400, "Send a WebP or PNG data URL.")
    try:
        image = Image.open(io.BytesIO(base64.b64decode(data, validate=True)))
        image.load()
    except Exception as error:
        raise HTTPException(400, "The picture could not be read.") from error
    image.thumbnail((512, 512))
    target = media_files.model3d_poster_path(resolved, cache)
    if target is None:
        raise HTTPException(404, "File not found.")
    _publish(target, lambda temporary: image.save(temporary, format="WEBP", quality=85))
    return {"saved": True}


def _forget_old_conversions(folder: Path, age_seconds: int = 24 * 3600):
    """Converted copies are saved elsewhere at once; a day later they go."""
    import shutil
    import time

    from ruinedfooocus.core.cache_maintenance import _jobs_active

    if not folder.is_dir() or _jobs_active():  # A queued job may use a converted copy.
        return
    cutoff = time.time() - age_seconds
    for entry in folder.iterdir():
        try:
            if entry.is_dir() and entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            pass


@router.get("/convert-formats", dependencies=[Depends(require_auth)])
def media_convert_formats(path: str = Query(...)):
    """The formats a video or audio file can be saved as."""
    from ruinedfooocus.core import media_convert

    return {"formats": media_convert.formats_for(_resolve_allowed_file(path))}


def _conversion_folder() -> Path:
    """A fresh folder in the cache's ``conversions``; day-old ones are removed."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root

    conversions = configured_cache_root(shared.path_manager) / "conversions"
    _forget_old_conversions(conversions)
    return conversions / uuid.uuid4().hex


def _converted(target: Path, **extra) -> dict:
    """The response for a converted copy; a guest may open what it converted."""
    from ruinedfooocus.integrations.media_paths import media_file_url
    from ruinedfooocus.server.security_policy import CURRENT_GUEST, grant

    grant(CURRENT_GUEST.get(), target)
    return {"path": str(target), "url": media_file_url(target), "filename": target.name, **extra}


@router.post("/convert", dependencies=[Depends(require_auth)])
def convert_media_file(body: dict):
    """Write a converted copy to the cache; the page then saves it where the user picks."""
    from ruinedfooocus.core import media_convert

    source = _resolve_allowed_file(str(body.get("path") or ""))
    fmt = str(body.get("format") or "").lower()
    if fmt not in media_convert.TARGETS:
        raise HTTPException(400, f"Unknown format: {fmt}")
    try:
        target = media_convert.convert(source, fmt, _conversion_folder())
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except Exception as error:
        raise HTTPException(500, f"Could not convert {source.name}: {error}") from error
    return _converted(target)


class ExtractAudioRequest(BaseModel):
    path: str
    format: str = "wav"


@router.post("/extract-audio", dependencies=[Depends(require_auth)])
def extract_audio(body: ExtractAudioRequest):
    """A video's soundtrack as an audio file, for Audio -> Process or a download."""
    from ruinedfooocus.core import media_convert

    source = _resolve_allowed_file(body.path)
    fmt = body.format.lower()
    try:
        target = media_convert.extract_audio(source, _conversion_folder(), fmt)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except Exception as error:
        raise HTTPException(500, f"Could not extract audio from {source.name}: {error}") from error
    return _converted(target, format=fmt)


@router.get("/mesh-export-formats", dependencies=[Depends(require_auth)])
def mesh_export_formats(path: str = Query(...)):
    """The formats a 3D result can be exported as, for Blender, Unity and others."""
    from ruinedfooocus.core import mesh_export

    return {"formats": mesh_export.formats_for(_resolve_allowed_file(path))}


class MeshExportRequest(BaseModel):
    path: str
    format: str


@router.post("/mesh-export", dependencies=[Depends(require_auth)])
def export_mesh(body: MeshExportRequest):
    """Write a 3D result as GLB, glTF (zip), OBJ + MTL + textures (zip), STL or PLY."""
    from ruinedfooocus.core import mesh_export

    source = _resolve_allowed_file(body.path)
    fmt = body.format.lower()
    try:
        result = mesh_export.export(source, fmt, _conversion_folder())
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except Exception as error:
        raise HTTPException(500, f"Could not export {source.name}: {error}") from error
    return _converted(
        result["path"], format=fmt, textures=result["textures"], warnings=result["warnings"]
    )


@router.post("/upload", dependencies=[Depends(require_auth)])
async def upload_media_file(file: UploadFile = File(...)):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.integrations.media_paths import media_file_url, upload_folder

    filename = Path(file.filename or "upload.png").name
    suffix = Path(filename).suffix.lower() or ".png"
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(400, f"Unsupported upload file type: {suffix}")

    limit = MAX_MEDIA_UPLOAD_BYTES if suffix in _MEDIA_UPLOAD_SUFFIXES else MAX_UPLOAD_BYTES
    upload_dir = Path(upload_folder(shared.path_manager))
    upload_id = uuid.uuid4().hex
    target = (upload_dir / f"{upload_id}{suffix}").resolve()
    if not target.is_relative_to(upload_dir.resolve()):
        raise HTTPException(400, "Invalid upload destination.")

    tmp = target.with_suffix(target.suffix + ".tmp")
    size = 0
    try:
        with tmp.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(
                        413, f"Uploaded file exceeds the {limit // (1024 * 1024)} MiB limit."
                    )
                out.write(chunk)
        if not size:
            raise HTTPException(400, "Uploaded file is empty.")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    from ruinedfooocus.server.security_policy import CURRENT_GUEST, grant

    # A guest may use (and see) what it uploaded; nothing else in the upload folder.
    grant(CURRENT_GUEST.get(), target)

    width = None
    height = None
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff", ".tif"}:
        try:
            from PIL import Image

            with Image.open(target) as img:
                width, height = img.size
        except Exception:
            pass

    return {
        "upload_id": upload_id,
        "filename": filename,
        "path": str(target),
        "url": media_file_url(target),
        "width": width,
        "height": height,
        "size": size,
    }
