"""Gallery browsing, search, metadata inspection, and deletion routes."""

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query

from ruinedfooocus.core.media_files import sidecar, suffix_kind
from ruinedfooocus.server.auth import require_owner_mode

router = APIRouter(prefix="/api/v1/gallery", tags=["gallery"])


def _get_browser():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.gallery.imagebrowser import ImageBrowser

    browser = shared.shared_cache.get("browser")
    if browser is None:
        browser = ImageBrowser()
        shared.shared_cache["browser"] = browser
    return browser


def gallery_folder_paths() -> list[Path]:
    """The output folder and the archive folders: what this profile's Gallery shows."""
    import ruinedfooocus.app.state as shared

    return [
        Path(folder).expanduser().resolve()
        for folder in (
            shared.path_manager.model_paths["temp_outputs_path"],
            *shared.settings.default_settings.get("archive_folders", []),
        )
    ]


@router.get("", dependencies=[Depends(require_owner_mode)])
def list_gallery(
    q: str = Query("", description="Search query"),
    folder: str = Query("", description="Optional folder filter"),
    sort: str = Query("newest", description="newest | oldest | name"),
    page: int = Query(1, ge=1),
    page_size: int = Query(48, ge=1, le=100),
    kind: str = Query("", description="image | video | audio | recording | 3d; empty lists all"),
):
    import os
    from ruinedfooocus.features.gallery.index_store import (
        IMAGE_ROWS,
        KIND_ROWS,
        folder_rows,
        index_connection,
        matches,
        search_rows,
    )
    from ruinedfooocus.core.recycle_bin import can_recycle
    from ruinedfooocus.features.gallery.imagebrowser import saved_parameters
    from ruinedfooocus.integrations.media_paths import media_file_url

    browser = _get_browser()
    # A folder on an unplugged drive is left out: its files can't be shown, and their
    # rows stay for when it is back.
    folders = [folder for folder in gallery_folder_paths() if folder.is_dir()]
    # Once per set of folders, and again when that scan failed (another RF wrote the index).
    unchecked = bool(folders) and getattr(browser, "_rf_checked_folders", None) != folders
    scanned = unchecked and browser.needs_scan(folders)
    if scanned:
        browser.update_images()
        if not browser.scan_failed:
            browser._rf_checked_folders = folders

    inside, prefixes = folder_rows(folders)
    clauses = [KIND_ROWS.get(kind, IMAGE_ROWS), inside]
    params: list[object] = [*prefixes]
    if q.strip():
        found, words = search_rows(q)
        clauses.append(found)
        params.extend(words)
    if folder.strip():
        resolved_folder = str(Path(folder.strip()).expanduser().resolve())
        prefix_os = resolved_folder.rstrip("\\/") + os.sep
        prefix_posix = resolved_folder.replace("\\", "/").rstrip("/") + "/"
        clauses.append("(fullpath = ? OR instr(fullpath, ?) = 1 OR instr(fullpath, ?) = 1)")
        params.extend([resolved_folder, prefix_os, prefix_posix])
    where_sql = " AND ".join(clauses)
    order_sql = {
        "oldest": "COALESCE(mtime_ns, 0) ASC, rowid ASC",
        "name": "Upper(path) ASC, fullpath ASC",
    }.get(sort, "COALESCE(mtime_ns, 0) DESC, rowid DESC")

    with index_connection(browser) as conn:
        conn.create_function("rf_matches", 3, matches, deterministic=True)
        total = conn.execute(f"SELECT count(*) FROM images WHERE {where_sql}", params).fetchone()[0]
        if total == 0 and not q.strip() and not folder.strip() and unchecked and not scanned:
            browser.update_images()
            if not browser.scan_failed:
                browser._rf_checked_folders = folders
            total = conn.execute(
                f"SELECT count(*) FROM images WHERE {where_sql}", params
            ).fetchone()[0]
        pages = max(1, (total + page_size - 1) // page_size)
        safe_page = min(page, pages)
        offset = (safe_page - 1) * page_size
        rows = conn.execute(
            f"SELECT fullpath, path, json FROM images WHERE {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
            [*params, page_size, offset],
        ).fetchall()

    items = []
    missing = []
    for fullpath, relpath, raw_json in rows:
        if not Path(fullpath).is_file():
            # Deleted outside RF: drop it instead of showing a broken tile. A folder that
            # went away since the page was read keeps its rows.
            if any(root.is_dir() for root in folders if Path(fullpath).is_relative_to(root)):
                missing.append((fullpath,))
            continue
        meta = {}
        try:
            meta = json.loads(raw_json) if raw_json else {}
        except (ValueError, TypeError):
            meta = {}
        params_meta = saved_parameters(meta.get("parameters"))

        prompt_val = params_meta.get("Prompt") or params_meta.get("prompt") or ""
        model_val = (
            params_meta.get("base_model_name")
            or params_meta.get("model")
            or (params_meta.get("controlnet") or {}).get("type", "")
            or params_meta.get("kind", "")
        )
        seed_val = (
            params_meta.get("seed")
            if params_meta.get("seed") is not None
            else params_meta.get("Seed")
        )

        items.append(
            {
                "path": fullpath,
                "relative_path": relpath,
                "filename": Path(fullpath).name,
                "image_url": media_file_url(fullpath),
                "thumbnail_url": media_file_url(fullpath, thumb=True),
                "width": meta.get("width") or params_meta.get("width"),
                "height": meta.get("height") or params_meta.get("height"),
                "prompt": prompt_val,
                "model": model_val,
                "seed": seed_val,
                "kind": suffix_kind(fullpath),
                "duration": meta.get("duration"),
                "recycles": can_recycle(fullpath),
            }
        )

    if missing:
        with index_connection(browser) as conn:
            conn.executemany("DELETE FROM images WHERE fullpath = ?", missing)
            conn.commit()
        total -= len(missing)
    return {
        "items": items,
        "total": total,
        "page": safe_page,
        "pages": pages,
        "page_size": page_size,
        "outputs_root": str(gallery_folder_paths()[0]),
    }


@router.post("/refresh", dependencies=[Depends(require_owner_mode)])
def refresh_gallery():
    from ruinedfooocus.core.translation_manager import request_locale

    browser = _get_browser()
    status = browser.update_images(locale=request_locale())
    return {"status": status}


@router.get("/folders", dependencies=[Depends(require_owner_mode)])
def gallery_folders():
    outputs, *archives = gallery_folder_paths()
    folders = [{"label": "Outputs", "path": str(outputs)}]
    for idx, folder in enumerate(archives):
        folders.append({"label": folder.name or f"Archive {idx + 1}", "path": str(folder)})
    return {"folders": folders}


@router.get("/item", dependencies=[Depends(require_owner_mode)])
def get_gallery_item(path: str = Query(...)):
    from ruinedfooocus.features.gallery.imagebrowser import (
        format_metadata,
        get_media_metadata,
        get_png_metadata,
    )
    from ruinedfooocus.integrations.media_paths import media_file_url

    if "\x00" in path:
        raise HTTPException(400, "Invalid file path.")
    target = Path(path).expanduser().resolve()
    from ruinedfooocus.server.routes.media import _allowed_roots

    allowed_roots = (*gallery_folder_paths(), *_allowed_roots())
    if not any(target.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(403, "Only images inside output, archive or app folders can be viewed.")
    if not target.is_file():
        raise HTTPException(404, "Image not found.")
    try:
        raw_meta = (
            get_png_metadata(str(target))
            if target.suffix.lower() == ".png"
            else get_media_metadata(target)
        )
    except (OSError, ValueError) as error:  # Not a picture or media file it can read.
        raise HTTPException(415, "This file is not a picture, video, audio or 3D file.") from error
    # The readers return what the file says; where it is comes from the request.
    formatted = format_metadata({**raw_meta, "file_path": str(target)})
    return {
        "path": str(target),
        "filename": target.name,
        "image_url": media_file_url(target),
        "kind": suffix_kind(target),
        "metadata": formatted,
        "raw_metadata": raw_meta,
    }


@router.delete("/item", dependencies=[Depends(require_owner_mode)])
def delete_gallery_item(
    path: str = Query(...),
    permanent: bool = Query(False, description="Delete for good, not to the Recycle Bin"),
):
    from ruinedfooocus.core import recycle_bin
    from ruinedfooocus.features.gallery.index_store import index_connection

    browser = _get_browser()
    try:
        target = Path(path).expanduser().resolve(strict=True)
    except OSError as error:
        raise HTTPException(404, "Image not found.") from error

    if not any(target.is_relative_to(root) for root in gallery_folder_paths()):
        raise HTTPException(403, "Only images inside output or archive folders can be deleted.")

    if not permanent and not recycle_bin.can_recycle(target):
        raise HTTPException(409, "The drive of this file has no Recycle Bin.")
    remove = Path.unlink if permanent else recycle_bin.recycle
    try:
        remove(target)
    except OSError as error:  # Windows keeps a file that another program has open.
        raise HTTPException(409, f"Could not delete it: {error.strerror or error}") from error
    try:
        remove(sidecar(target))  # A video's saved settings go with it.
    except OSError:  # It has none, or it may stay: the file itself is gone.
        pass
    with index_connection(browser) as conn:
        conn.execute("DELETE FROM images WHERE fullpath = ?", (str(target),))
        conn.commit()
    return {"deleted": str(target), "recycled": not permanent}
