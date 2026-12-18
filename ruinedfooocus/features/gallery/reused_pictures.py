"""An exact repeat (same model, prompt, seed and settings) comes back from ComfyUI's
cache with the same pixels; the picture already saved is shown again instead of a
byte-identical copy."""

import hashlib
from pathlib import Path

# Pictures saved this session: (pixels, settings) digest -> path, newest last.
_SAVED = {}
_MAX = 64


def _key(image, parameters):
    digest = hashlib.sha256()
    digest.update(f"{image.mode}{image.size}".encode())
    digest.update(image.tobytes())
    digest.update(parameters.encode("utf-8"))
    return digest.hexdigest()


def same_picture(image, parameters):
    """The saved file of an identical earlier result (same pixels and recorded
    settings), or None. Only files that still exist count."""
    path = _SAVED.get(_key(image, parameters))
    if path is not None and Path(path).is_file():
        return path
    return None


def remember(image, parameters, path):
    _SAVED[_key(image, parameters)] = str(path)
    while len(_SAVED) > _MAX:
        _SAVED.pop(next(iter(_SAVED)))
