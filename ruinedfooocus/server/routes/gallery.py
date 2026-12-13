"""Gallery browsing, search, metadata inspection, and deletion routes."""

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query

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


@router.get("", dependencies=[Depends(require_owner_mode)])
def list_gallery(
    q: str = Query("", description="Search query"),
    folder: str = Query("", description="Optional folder filter"),
    sort: str = Query("newest", description="newest | oldest | name"),
    page: int = Query(1, ge=1),
    page_size: int = Query(48, ge=1, le=100),
):
    from ruinedfooocus.features.gallery.index_store import IMAGE_ROWS, index_connection
    from ruinedfooocus.integrations.media_paths import media_file_url

    browser = _get_browser()
    if browser.needs_initial_scan():
        browser.update_images(only_if_uninitialized=True)

    clauses = [IMAGE_ROWS]
    params = []
    if q.strip():
        clauses.append("(json LIKE ? OR fullpath LIKE ? OR path LIKE ?)")
        like = f"%{q.strip()}%"
        params.extend([like, like, like])
    if folder.strip():
        clauses.append("fullpath LIKE ?")
        params.append(f"{folder.strip()}%")
    where_sql = " AND ".join(clauses)
    order_sql = {
        "oldest": "rowid ASC",
        "name": "path ASC",
    }.get(sort, "rowid DESC")

    with index_connection(browser) as conn:
        total = conn.execute(f"SELECT count(*) FROM images WHERE {where_sql}", params).fetchone()[0]
        pages = max(1, (total + page_size - 1) // page_size)
        safe_page = min(page, pages)
        offset = (safe_page - 1) * page_size
        rows = conn.execute(
            f"SELECT fullpath, path, json FROM images WHERE {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
            [*params, page_size, offset],
        ).fetchall()

    items = []
    for fullpath, relpath, raw_json in rows:
        meta = {}
        try:
            meta = json.loads(raw_json) if raw_json else {}
        except (ValueError, TypeError):
            meta = {}
        params_meta = {}
        if isinstance(meta.get("parameters"), str):
            try:
                params_meta = json.loads(meta["parameters"])
            except (ValueError, TypeError):
                params_meta = {}
        elif isinstance(meta.get("parameters"), dict):
            params_meta = meta["parameters"]

        items.append(
            {
                "path": fullpath,
                "relative_path": relpath,
                "filename": Path(fullpath).name,
                "image_url": media_file_url(fullpath),
                "thumbnail_url": media_file_url(fullpath, thumb=True),
                "width": meta.get("width") or params_meta.get("width"),
                "height": meta.get("height") or params_meta.get("height"),
                "prompt": params_meta.get("Prompt", ""),
                "model": params_meta.get("base_model_name", ""),
                "seed": params_meta.get("seed"),
            }
        )

    return {
        "items": items,
        "total": total,
        "page": safe_page,
        "pages": pages,
        "page_size": page_size,
    }


@router.post("/refresh", dependencies=[Depends(require_owner_mode)])
def refresh_gallery():
    from ruinedfooocus.core.translation_manager import request_locale

    browser = _get_browser()
    status = browser.update_images(locale=request_locale())
    return {"status": status}


@router.get("/folders", dependencies=[Depends(require_owner_mode)])
def gallery_folders():
    import ruinedfooocus.app.state as shared

    outputs = Path(shared.path_manager.model_paths["temp_outputs_path"]).resolve()
    archives = [Path(p).resolve() for p in shared.settings.default_settings.get("archive_folders", [])]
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

    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise HTTPException(404, "Image not found.")
    raw_meta = (
        get_png_metadata(str(target))
        if target.suffix.lower() == ".png"
        else get_media_metadata(target)
    )
    formatted = format_metadata(raw_meta)
    return {
        "path": str(target),
        "filename": target.name,
        "image_url": media_file_url(target),
        "metadata": formatted,
        "raw_metadata": raw_meta,
    }


@router.delete("/item", dependencies=[Depends(require_owner_mode)])
def delete_gallery_item(path: str = Query(...)):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.gallery.index_store import index_connection

    browser = _get_browser()
    try:
        target = Path(path).expanduser().resolve(strict=True)
    except OSError as error:
        raise HTTPException(404, "Image not found.") from error

    allowed = [
        Path(shared.path_manager.model_paths["temp_outputs_path"]).expanduser().resolve(),
        *[
            Path(p).expanduser().resolve()
            for p in shared.settings.default_settings.get("archive_folders", [])
        ],
    ]
    if not any(target.is_relative_to(root) for root in allowed):
        raise HTTPException(403, "Only images inside output or archive folders can be deleted.")

    target.unlink(missing_ok=True)
    with index_connection(browser) as conn:
        conn.execute("DELETE FROM images WHERE fullpath = ?", (str(target),))
        conn.commit()
    return {"deleted": str(target)}
