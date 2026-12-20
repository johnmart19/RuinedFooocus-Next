"""Speculative-decoding drafters that run beside a chat model in llama.cpp.

A publisher ships the drafter as its own GGUF named after the model it drafts for
(meta-models' "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" beside
"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"). The file's own architecture decides it
is a drafter and which --spec-type llama.cpp needs; a name alone does not.
"""

import re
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
DRAFT_TOKENS = 15  # The most a drafter is asked for (Muse's DFlash-2: block 16 - 1).
# Off CUDA a short draft wins. RX 7900 XTX, Vulkan, llama.cpp b13559, Muse Glimmer
# 1.5 with its DFlash drafter, same 600-token answer: 98 tok/s drafting 3, 80 at 4
# and 7, 61 at 15, 47 without. Unsloth also drafts 3 on ROCm and Vulkan. CUDA keeps
# the publisher's block_size - 1 (not measured here).
NON_CUDA_DRAFT_TOKENS = 3
# Built-in multi-token prediction (a NextN head inside the model): Unsloth measured
# 2 as fastest for Qwen4 (deeper drafts were slower).
MTP_TOKENS = 2
# A quantization at the end of a GGUF name: Q4_K_M, UD-Q3_K_XL, IQ4_XS, Q8_0, BF16...
_QUANT = re.compile(r"[-_.](?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?)$", re.I)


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


def base_name(name):
    """A GGUF's model name without its split part and quantization:
    "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" -> "Qwen4-35B-A3B"."""
    from ruinedfooocus.features.chat import gguf_split

    name = Path(str(name)).name
    found = gguf_split.part(name)
    stem = found[0] if found else Path(name).stem
    return _QUANT.sub("", stem)


def drafter_for(model, folders=()):
    """(drafter path, spec type) for a chat model, or None: "<arch>-<model file>"
    beside it or in another chat folder, whose header is that drafter type. A
    drafter in another quantization of the same model also fits (Unsloth ships
    "dflash-Qwen4-35B-A3B-Q8_0.gguf" for every quant of Qwen4-35B-A3B)."""
    model = Path(model)
    roots = list(dict.fromkeys([model.parent, *(Path(folder) for folder in folders)]))
    for prefix in PREFIXES:
        for root in roots:
            candidate = root / f"{prefix}{model.name}"
            architecture = drafter_architecture(candidate)
            if architecture:
                return candidate.resolve(), SPEC_TYPES[architecture]
    wanted = base_name(model.name).casefold()
    for root in roots:
        try:
            names = sorted(path.name for path in root.iterdir())
        except OSError:
            continue
        for name in names:
            prefix = next((p for p in PREFIXES if name.lower().startswith(p)), None)
            if prefix and base_name(name[len(prefix) :]).casefold() == wanted:
                architecture = drafter_architecture(root / name)
                if architecture:
                    return (root / name).resolve(), SPEC_TYPES[architecture]
    return None


def _model_numbers(path, *suffixes):
    """{suffix: value} of ``<architecture>.<suffix>`` keys in a GGUF header."""
    try:
        stat = Path(path).stat()
    except OSError:
        return {}
    return dict(_cached_numbers(str(path), (stat.st_size, stat.st_mtime_ns), suffixes))


@lru_cache(maxsize=512)
def _cached_numbers(path, signature, suffixes):
    from ruinedfooocus.features.models.gguf_metadata import (
        read_scalar_numbers,
        read_scalar_strings,
    )

    try:
        architecture = read_scalar_strings(path, {"general.architecture"}).get(
            "general.architecture"
        )
        if not architecture:
            return ()
        found = read_scalar_numbers(path, [f"{architecture}.{suffix}" for suffix in suffixes])
    except (OSError, ValueError):
        return ()
    return tuple((key.removeprefix(f"{architecture}."), value) for key, value in found.items())


def built_in_mtp(model):
    """True for a model with its own multi-token prediction head (Qwen4's NextN)."""
    return _model_numbers(model, "nextn_predict_layers").get("nextn_predict_layers", 0) > 0


def drafter_arguments(model, *, gpu, folders=(), backend=None):
    """llama-server arguments for speculative decoding: the model's own MTP head when
    it has one (llama.cpp skips that head unless asked), else a matching drafter."""
    if built_in_mtp(model):
        # A separate drafter of the same model (Unsloth's DFlash for Qwen4) is slower
        # than the built-in head on this llama.cpp, Unsloth measured; MTP wins.
        return ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(MTP_TOKENS)]
    found = drafter_for(model, folders)
    if found is None:
        return []
    path, spec_type = found
    # A DFlash drafter predicts at most block_size - 1 tokens per step.
    block = _model_numbers(path, "block_size").get("block_size")
    tokens = min(DRAFT_TOKENS, block - 1) if block and block > 1 else DRAFT_TOKENS
    if not str(backend or "").startswith("CUDA"):
        tokens = min(tokens, NON_CUDA_DRAFT_TOKENS)
    return [
        "--model-draft",
        str(path),
        "--spec-type",
        spec_type,
        "--spec-draft-n-max",
        str(tokens),
        "--spec-draft-ngl",
        "999" if gpu else "0",
    ]


def lookup_table_arguments(model):
    """Keep an n-gram lookup table (Qwen4's "engram", ~11.5 GB in its own split part)
    in system RAM: only the core weights belong in VRAM."""
    if _model_numbers(model, "ple.layers"):
        return ["-ot", "per_layer_token_embd=CPU"]
    return []
