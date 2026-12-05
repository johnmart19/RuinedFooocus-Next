from ruinedfooocus.core.paths import asset_path
import gradio as gr
from pathlib import Path
from urllib.parse import quote
import ruinedfooocus.app.state as shared
from ruinedfooocus.app.state import (
    state,
    settings,
)
import ruinedfooocus.features.automation.search_pipeline as search_pipeline
from fastapi.responses import Response
from io import BytesIO
from PIL import Image, ImageOps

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
    """Build a Gradio URL without Windows separators or browser dot segments."""
    path = Path(filename).resolve().as_posix()
    return shared.local_url.rstrip("/") + "/gradio_api/file=" + quote(path, safe="/:")


# "secret" pi slideshow
def get_last_image() -> str:
    """
    Internal use for the secret pi slideshow
    """
    global state
    if "last_image" in state:
        candidate = Path(state["last_image"])
        if candidate.is_file():
            return candidate.resolve().as_posix()
    return Path(str(asset_path("logo.png"))).resolve().as_posix()


def add_api():

    import ruinedfooocus.app.api_runtime as api_runtime

    def api_llama(system: str, user: str) -> str:
        """
        Ask the local chat model selected in RuinedFooocus for a reply.

        Args:
            system: Instructions for the model, such as its role or answer style.
            user: The message to answer.
        Returns:
            The model's reply text.
        """
        model, selected = api_runtime.configured_chat_model()
        result = api_runtime.wait_for_result(
            api_runtime.chat(
                {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "max_tokens": settings.default_settings.get("llm_hp_max_tokens", 256),
                },
                selected,
            )
        )
        return result["choices"][0]["message"]["content"] or user

    gr.api(api_llama, api_name="llama")

    def api_generate_image(prompt: str) -> dict:
        """
        Generate one image with the image model and settings selected in RuinedFooocus.

        Args:
            prompt: Description of the image to generate.
        Returns:
            The generated image file.
        """
        files = api_runtime.wait_for_result(api_runtime.legacy_images(prompt))
        return {"path": str(files[0]), "meta": {"_type": "gradio.FileData"}}

    gr.api(api_generate_image, api_name="generate_image")

    # Search
    def api_search(text: str) -> list[str]:
        """
        Search the RuinedFooocus image library by prompt and metadata text.

        Args:
            text: Words to match. Start with "max:N" to return up to N images (default 10).
        Returns:
            URLs of the matching images.
        """
        prompt = f"search: max:10 {text}"
        files = search_pipeline.search(prompt)
        result = []
        for file in files:
            result.append(image_file_url(file))
        return result

    gr.api(api_search, api_name="search")

    def api_version() -> str:
        """
        Look up the running RuinedFooocus version.

        Returns:
            The version string.
        """
        from version import version

        return version

    gr.api(api_version, api_name="api_version")

    # "secret" pi slideshow: callable by name, but not listed for API docs or MCP
    # because it returns a server-side path.
    gr.api(get_last_image, api_name="last_image", api_visibility="undocumented")


def add_fastapi():
    from fastapi import HTTPException, Request
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.gallery.slideshow import add_slideshow_route
    from ruinedfooocus.features.image_processing import native_image_formats
    from ruinedfooocus.integrations.web_access import require_ui_login

    def last_image(request: Request, w: int = 0, h: int = 0, format: str = "PNG"):
        require_ui_login(request)
        if request.app.auth is None and request.headers.get("sec-fetch-site") == "cross-site":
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

    shared.server_app.add_api_route("/last_image", last_image, methods=["GET"])
    add_slideshow_route(shared.server_app, shared.shared_cache["browser"], settings)
