"""Serve one indexed Gallery image per slideshow transition."""

from pathlib import Path
from urllib.parse import quote

from fastapi import HTTPException, Request
from fastapi.responses import RedirectResponse
from PIL import Image

from ruinedfooocus.core.cache_contract import configured_cache_root
from ruinedfooocus.features.gallery.index_store import IMAGE_ROWS, index_connection
from ruinedfooocus.features.image_processing.native_image_formats import display_image
from ruinedfooocus.integrations.web_access import require_ui_login


def add_slideshow_route(app, browser, settings):
    @app.get("/gallery/slideshow/frame", include_in_schema=False)
    def slideshow_frame(request: Request):
        require_ui_login(request)
        if browser.needs_initial_scan():
            browser.update_images(only_if_uninitialized=True)
        with index_connection(browser) as connection:
            # Close the index before opening files or creating a display copy.
            candidates = connection.execute(
                f"SELECT fullpath FROM images WHERE {IMAGE_ROWS} ORDER BY random() LIMIT 8"
            ).fetchall()

        manager = browser.path_manager
        roots = [
            Path(folder).expanduser().resolve()
            for folder in (
                manager.model_paths["temp_outputs_path"],
                *settings.default_settings.get("archive_folders", []),
            )
        ]
        for (filename,) in candidates:
            try:
                path = Path(filename).resolve(strict=True)
                if not any(path.is_relative_to(root) for root in roots) or not path.is_file():
                    continue
                preview = display_image(path, configured_cache_root(manager))
            except (OSError, ValueError, Image.DecompressionBombError):
                continue
            # Use the existing authenticated file route, including for LAN and
            # subpath deployments. Full-size originals remain on disk.
            prefix = request.scope.get("root_path", "").rstrip("/")
            return RedirectResponse(
                f"{prefix}/gradio_api/file={quote(preview.as_posix(), safe='/:')}"
            )
        raise HTTPException(404, "No Gallery image is available.")
