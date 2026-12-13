"""Shared FastAPI media/legacy routes (last_image, slideshow)."""

from io import BytesIO
from pathlib import Path

from fastapi.responses import Response
from PIL import Image, ImageOps

from ruinedfooocus.app.state import settings, state
import ruinedfooocus.app.state as shared
from ruinedfooocus.core.paths import asset_path
from ruinedfooocus.integrations.media_paths import media_file_url

LAST_IMAGE_MAX_SIDE = 16_384
LAST_IMAGE_FORMATS = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "AVIF": "image/avif",
    "GIF": "image/gif",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
    "ICO": "image/x-icon",
}
LAST_IMAGE_FORMAT_ALIASES = {"JPG": "JPEG", "TIF": "TIFF"}


def image_file_url(filename):
    """Build an authenticated backend URL for a local image file."""
    return media_file_url(filename, base_url=shared.local_url.rstrip("/"))


def get_last_image() -> str:
    """Return the path to the most recently generated image or the bundled logo."""
    if "last_image" in state:
        candidate = Path(state["last_image"])
        if candidate.is_file():
            return candidate.resolve().as_posix()
    return Path(str(asset_path("logo.png"))).resolve().as_posix()


def add_fastapi(app=None):
    from fastapi import HTTPException, Request
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.gallery.slideshow import add_slideshow_route
    from ruinedfooocus.features.image_processing import native_image_formats
    from ruinedfooocus.integrations.web_access import require_ui_login

    target_app = app or shared.server_app

    def last_image(request: Request, w: int = 0, h: int = 0, format: str = "PNG"):
        require_ui_login(request)
        auth = getattr(request.app.state, "auth", None) if hasattr(request.app, "state") else None
        if auth is None and request.headers.get("sec-fetch-site") == "cross-site":
            raise HTTPException(403, "Open the last image from this app or a direct client.")
        kind = format.upper()
        kind = LAST_IMAGE_FORMAT_ALIASES.get(kind, kind)
        if kind not in LAST_IMAGE_FORMATS:
            raise HTTPException(400, "Choose a supported still-image format.")
        if min(w, h) < 0 or max(w, h) > LAST_IMAGE_MAX_SIDE:
            raise HTTPException(400, f"Use dimensions from 0 to {LAST_IMAGE_MAX_SIDE:,}.")

        max_pixels = native_image_formats.MAX_PIXELS
        filename = native_image_formats.display_image(
            get_last_image(), configured_cache_root(shared.path_manager)
        )
        try:
            with Image.open(filename) as source:
                ow, oh = source.size
                if ow * oh > max_pixels:
                    raise HTTPException(400, f"The source image exceeds {max_pixels:,} pixels.")
                source = ImageOps.exif_transpose(source)
                ow, oh = source.size
                if w or h:
                    w = w or max(1, ow * h // oh)
                    h = h or max(1, oh * w // ow)
                else:
                    w, h = source.size
                if max(w, h) > LAST_IMAGE_MAX_SIDE or w * h > max_pixels:
                    raise HTTPException(
                        400,
                        f"Use up to {LAST_IMAGE_MAX_SIDE:,} pixels per side and {max_pixels:,} pixels total.",
                    )
                image = source
                if (w, h) != source.size:
                    image = ImageOps.fit(source, (w, h), method=Image.Resampling.LANCZOS)
                if kind in ("JPEG", "BMP") and image.mode not in ("RGB", "L"):
                    image = image.convert("RGB")
                elif image.mode not in ("RGB", "RGBA", "L", "LA", "P"):
                    image = image.convert("RGBA" if "A" in image.mode else "RGB")
                buf = BytesIO()
                image.save(buf, format=kind)
        except HTTPException:
            raise
        except (Image.DecompressionBombError, OSError, ValueError) as error:
            raise HTTPException(
                400, "The last image cannot be read or converted to the requested format."
            ) from error
        return Response(content=buf.getvalue(), media_type=LAST_IMAGE_FORMATS[kind])

    target_app.add_api_route("/last_image", last_image, methods=["GET"])
    add_slideshow_route(target_app, shared.shared_cache["browser"], settings)
