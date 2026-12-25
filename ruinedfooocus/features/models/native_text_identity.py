"""Passive names for newly distinct native encoder roles, never model loading."""

import ast
from enum import Enum
from functools import lru_cache
from types import SimpleNamespace

NEW_NATIVE_TEXT_TYPES = frozenset({"WEVISONE_2B", "WEVISONE_4B", "QWEN3VL_2B"})


def _source():
    from ruinedfooocus.core.paths import APP_ROOT

    return APP_ROOT / "repositories/ComfyUI/comfy/sd.py"


def _definitions(signature, names, scope):
    from pathlib import Path
    from ruinedfooocus.features.models.model_identity import file_signature

    path = Path(signature[0])
    if tuple(file_signature(path)) != signature:
        raise OSError("Native encoder source changed during inspection.")
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024 or tuple(file_signature(path)) != signature:
        raise ValueError("Native encoder source is oversized or changed.")
    tree = ast.parse(raw, filename=str(path))
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    if {node.name for node in selected} != names:
        raise ValueError("The native encoder header contract is unavailable.")
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)


@lru_cache(maxsize=4)
def _detector(signature, muse_signature):
    # detect_te_model calls Muse's header check before checking Qwen and other
    # encoders. Importing either whole module would load the image runtime.
    muse = {}
    _definitions(muse_signature, {"is_muse_state_dict"}, muse)
    encoders = SimpleNamespace(
        muse_glimmer=SimpleNamespace(is_muse_state_dict=muse["is_muse_state_dict"])
    )
    scope = dict(Enum=Enum, comfy=SimpleNamespace(text_encoders=encoders))
    _definitions(signature, {"TEModel", "detect_te_model"}, scope)
    return scope["detect_te_model"]


def passive_native_text_type(shapes, *, allowed_types=NEW_NATIVE_TEXT_TYPES):
    """Return only reviewed new native enum names; other families stay unchanged.
    ``allowed_types=None`` returns any type ComfyUI's detector names (Autodetect
    only asks whether a file is a text encoder)."""
    from ruinedfooocus.features.models.model_identity import file_signature

    if not isinstance(shapes, dict) or len(shapes) > 100000:
        return None
    values = {}
    for key, shape in shapes.items():
        if (
            not isinstance(key, str)
            or not isinstance(shape, (list, tuple))
            or len(shape) > 8
            or any(type(size) is not int or not 0 <= size <= 2**31 for size in shape)
        ):
            return None
        values[key] = SimpleNamespace(shape=tuple(shape), ndim=len(shape))
    try:
        path = _source()
        sources = (path, path.parent / "text_encoders" / "muse_glimmer.py")
        before = tuple(tuple(file_signature(source)) for source in sources)
        result = _detector(*before)(values)
        name = getattr(result, "name", None)
        allowed = allowed_types is None or name in allowed_types
        after = tuple(tuple(file_signature(source)) for source in sources)
        return name if name and allowed and after == before else None
    except (
        OSError,
        SyntaxError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        IndexError,
        NameError,
        StopIteration,
    ):
        return None
