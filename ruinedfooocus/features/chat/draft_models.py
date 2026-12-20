"""Speculative-decoding drafters that run beside a chat model in llama.cpp.

A publisher ships the drafter as its own GGUF named after the model it drafts for
(meta-models' "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" beside
"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"). The file's own architecture decides it
is a drafter and which --spec-type llama.cpp needs; a name alone does not.
"""

from functools import lru_cache
from pathlib import Path

# GGUF architecture -> llama.cpp's --spec-type for it.
SPEC_TYPES = {
    "dflash": "draft-dflash",
    "dflash2": "draft-dflash2",
    "dspark": "draft-dspark",
    "eagle3": "draft-eagle3",
}
PREFIXES = tuple(f"{name}-" for name in SPEC_TYPES)
DRAFT_TOKENS = 15  # The publisher's recommended --spec-draft-n-max for DFlash-2.


@lru_cache(maxsize=256)
def _architecture(path, signature):
    from ruinedfooocus.features.models.gguf_metadata import read_gguf_header

    try:
        return read_gguf_header(Path(path))[1]
    except Exception:
        return None


def drafter_architecture(path):
    """The drafter architecture of a GGUF file, else None."""
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return None
    if path.suffix.lower() != ".gguf":
        return None
    architecture = _architecture(str(path), (stat.st_size, stat.st_mtime_ns))
    return architecture if architecture in SPEC_TYPES else None


def is_drafter_name(name):
    return Path(str(name)).name.lower().startswith(PREFIXES)


def drafter_for(model, folders=()):
    """(drafter path, spec type) for a chat model, or None: "<arch>-<model file>"
    beside it or in another chat folder, whose header is that drafter type."""
    model = Path(model)
    roots = [model.parent, *(Path(folder) for folder in folders)]
    for prefix in PREFIXES:
        for root in dict.fromkeys(roots):
            candidate = root / f"{prefix}{model.name}"
            architecture = drafter_architecture(candidate)
            if architecture:
                return candidate.resolve(), SPEC_TYPES[architecture]
    return None


def drafter_arguments(model, *, gpu, folders=()):
    found = drafter_for(model, folders)
    if found is None:
        return []
    path, spec_type = found
    return [
        "--model-draft",
        str(path),
        "--spec-type",
        spec_type,
        "--spec-draft-n-max",
        str(DRAFT_TOKENS),
        "--spec-draft-ngl",
        "999" if gpu else "0",
    ]
