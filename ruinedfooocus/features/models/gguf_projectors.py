"""Capture implicit native GGUF vision sources without opening tensor data."""

import ast
from dataclasses import dataclass
from functools import lru_cache
import logging
import os
from pathlib import Path
import re
from types import SimpleNamespace

from ruinedfooocus.features.models.gguf_metadata import _HeaderStream
from ruinedfooocus.features.models.model_identity import file_signature

KEY = "_native_gguf_projectors"


def _source():
    from ruinedfooocus.core.paths import APP_ROOT

    return APP_ROOT / "repositories/molbal_comfyui_gguf/loader.py"


def _directory_names(root):
    # Preserve native enumeration order and ambiguity behavior, with bounded work.
    with os.scandir(root) as entries:
        names = []
        for entry in entries:
            if len(names) == 16384:
                raise ValueError("Too many files beside the GGUF text encoder.")
            names.append(entry.name)
        return names


# What the node itself uses to pick a projector: only these run, without its torch imports.
_RESOLVER = {
    "strip_quant_suffix",
    "MmprojSelection",
    "is_mmproj_filename",
    "list_mmproj_sidecars",
    "resolve_mmproj_sidecar",
}


@lru_cache(maxsize=4)
def _resolver(signature):
    """The pinned node's own choice of a vision projector for a text encoder file."""
    path = Path(signature[0])
    if tuple(file_signature(path)) != signature:
        raise ValueError("Native GGUF source changed during inspection.")
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024 or tuple(file_signature(path)) != signature:
        raise ValueError("Native GGUF source is oversized or changed.")
    selected = [
        node
        for node in ast.parse(raw, filename=str(path)).body
        if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in _RESOLVER)
        or (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", "").startswith("MMPROJ_SELECTION_") for t in node.targets)
        )
    ]
    if {getattr(node, "name", None) for node in selected} - {None} != _RESOLVER:
        raise ValueError("The native GGUF projector resolver is unavailable.")
    scope = dict(os=SimpleNamespace(path=os.path, listdir=_directory_names), re=re, logging=logging)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return scope["resolve_mmproj_sidecar"]


def _uses_projector(path):
    selected = {}
    with path.open("rb") as stream:
        reader = _HeaderStream(stream, path)
        for key, kind in reader.fields():
            expected = {
                "general.architecture": 8,
                "comfy.gguf.qwen3vl.text_only": 7,
            }.get(key)
            if expected is None:
                reader.skip_value(kind)
            elif kind != expected:
                raise ValueError("Invalid GGUF text encoder metadata type.")
            else:
                selected[key] = reader.string(256) if kind == 8 else bool(reader.integer("?"))
        reader.unchanged(path)
    arch = selected.get("general.architecture")
    return arch in ("qwen2vl", "qwen35") or (
        arch == "qwen3vl" and not selected.get("comfy.gguf.qwen3vl.text_only", False)
    )


@dataclass(frozen=True)
class GGUFProjector:
    encoder: tuple
    source: tuple
    projector: tuple | None
    selected: str | None

    def verify(self):
        for signature in (self.encoder, self.source, self.projector):
            if signature is not None and tuple(file_signature(signature[0])) != signature:
                raise ValueError("A captured GGUF text encoder or projector changed. Submit again.")


def capture(paths):
    result = []
    for filename in paths:
        path = Path(filename).resolve()
        if path.suffix.casefold() != ".gguf":
            continue
        encoder = tuple(file_signature(path))
        if not _uses_projector(path):
            continue
        source = tuple(file_signature(_source()))
        name = _resolver(source)(str(path)).name
        target = path.parent / name if name else None
        item = GGUFProjector(
            encoder,
            source,
            tuple(file_signature(target)) if target else None,
            str(target) if target else None,
        )
        item.verify()
        result.append(item)
    return tuple(result)


def captured(data):
    value = (data or {}).get(KEY)
    if value is not None and (
        not isinstance(value, tuple) or any(not isinstance(item, GGUFProjector) for item in value)
    ):
        raise ValueError("Capture typed GGUF projector sources before loading.")
    if value is not None:
        for item in value:
            item.verify()
    return value


def capture_assets(data, artifacts):
    """Freeze local sources now; newly acquired encoders are resolved after preparation."""
    previous = captured(data)
    known = {item.encoder[0] for item in previous or ()}
    paths = [
        item.request.destination
        for item in artifacts
        if item.role == "clip"
        and item.request.destination.is_file()
        and str(item.request.destination.resolve()) not in known
    ]
    result = dict(data)
    result[KEY] = (*previous, *capture(paths)) if previous is not None else capture(paths)
    return result
