"""Admit Chat image references before Gradio decodes their pixels."""

import base64
from io import BytesIO

import gradio as gr
from PIL import Image, ImageOps

from ruinedfooocus.features.chat.llama_vision import check_image_size
from ruinedfooocus.features.image_processing.native_image_formats import MAX_PIXELS


# These Pillow readers expose dimensions before decoding a frame.
REFERENCE_FORMATS = ("AVIF", "BMP", "GIF", "JPEG", "PNG", "TIFF", "WEBP")


class ChatReferenceImage(gr.Image):
    is_template = True

    def preprocess(self, payload):
        if payload is None:
            return None
        try:
            source = payload.path
            if payload.url and payload.url.startswith("data:"):
                if len(payload.url) > 28_000_000:
                    raise ValueError("Input image exceeds the size limit.")
                source = BytesIO(base64.b64decode(payload.url.split(",", 1)[1], validate=True))
            if source is None:
                raise ValueError("Choose a still image.")
            with Image.open(source, formats=REFERENCE_FORMATS) as image:
                check_image_size(image, MAX_PIXELS)
                ImageOps.exif_transpose(image, in_place=True)
                return image.convert("RGBA")
        except (IndexError, OSError, Image.DecompressionBombError):
            raise gr.Error(
                "Choose a valid AVIF, BMP, GIF, JPEG, PNG, TIFF or WebP image.",
                print_exception=False,
            ) from None
        except ValueError as error:
            raise gr.Error(str(error), print_exception=False) from None
