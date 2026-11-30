"""Publish Gradio's cached output images whole.

Gradio stores an output image under a folder named by the hash of its encoded
bytes and writes the file in place. The same image sent to two components, or
sent again, rewrites that one path; an event reading it meanwhile gets a
truncated file ("broken PNG file"), seen after a 2560x1440 Editor result. The
path is content-addressed, so a complete file never needs rewriting: write it
once under a temporary name and rename it into place.
"""

import os
from pathlib import Path
import tempfile


def publish_once(path, data):
    """Make `path` hold `data` without it ever being readable half-written."""
    path = Path(path)
    if path.is_file() and path.stat().st_size == len(data):
        # `delete_cache` ages files by time; a reused file is as fresh as a new one.
        try:
            os.utime(path)
        except OSError:
            pass
        return path
    handle, staging = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".")
    try:
        with os.fdopen(handle, "wb") as output:
            output.write(data)
        try:
            os.replace(staging, path)
        except PermissionError:
            # Windows refuses to replace a file a reader has open. A complete copy
            # published by a concurrent call is the same content.
            if not (path.is_file() and path.stat().st_size == len(data)):
                raise
    finally:
        Path(staging).unlink(missing_ok=True)
    return path


def save_pil_to_cache(img, cache_dir, name="image", format="webp"):
    from gradio import processing_utils

    data = processing_utils.encode_pil_to_bytes(img, format)
    folder = Path(cache_dir) / processing_utils.hash_bytes(data)
    folder.mkdir(exist_ok=True, parents=True)
    return str(publish_once((folder / f"{name}.{format}").resolve(), data))


def install():
    """Route Gradio's image cache writes through `publish_once`. Safe to repeat."""
    from gradio import processing_utils

    processing_utils.save_pil_to_cache = save_pil_to_cache
