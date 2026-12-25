"""Cached scalar GGUF role metadata for the local Chat inventory."""

from functools import lru_cache
import re
from pathlib import Path

from ruinedfooocus.core.remembered import remembered
from ruinedfooocus.features.models.model_identity import file_signature


@lru_cache(maxsize=128)
@remembered("chat role")
def _role_metadata(path, signature):
    from ruinedfooocus.features.models.gguf_metadata import read_scalar_strings

    return read_scalar_strings(path, ("general.architecture", "general.type"))


def role_metadata(path):
    signature = tuple(file_signature(path))
    result = _role_metadata(signature[0], signature)
    if signature != tuple(file_signature(path)):
        raise ValueError("Model changed during role inspection; refresh when stable.")
    return dict(result)


def is_projector(path):
    if "mmproj" in Path(path).stem.casefold():
        return True
    try:
        metadata = role_metadata(path)
    except (
        OSError,
        ValueError,
        TypeError,
        ImportError,
        AttributeError,
        KeyError,
        IndexError,
        OverflowError,
    ):
        return False
    return metadata.get("general.architecture") in ("clip", "mmproj") or metadata.get(
        "general.type"
    ) in ("mmproj", "projector")


# Chat model families as their publishers write them: (name pattern, family). A number
# after it is the version ("Qwen3.8", "Gemma 4"), unless it is the size ("gpt-oss-20b").
FAMILIES = (
    ("muse[-_ ]?glimmer", "Muse Glimmer "),
    ("minicpm[-_ ]?v", "MiniCPM-V "),
    ("gpt[-_ ]?oss", "gpt-oss "),
    ("inkling", "Inkling "),
    ("smolvlm", "SmolVLM"),
    ("deepseek[-_ ]?v?", "DeepSeek "),
    ("mistral", "Mistral "),
    ("granite", "Granite "),
    ("gemma", "Gemma "),
    ("llama", "Llama "),
    ("qwen", "Qwen"),
    ("lfm", "LFM"),
    ("phi", "Phi "),
    ("glm", "GLM "),
)


def chat_family(path):
    """A chat model's family for badges: from its name, else its architecture. The name
    comes first: Qwen3.8 and MiniCPM-V 4.7 both have the architecture "qwen35"."""
    name = Path(path).name
    for pattern, family in FAMILIES:
        match = re.search(
            rf"(?<![a-z]){pattern}[-_ ]?(\d+(?:[._]\d+)?(?![\d.]*[bm]\b))?", name, re.I
        )
        if match:
            return (family + (match.group(1) or "").replace("_", ".")).strip()
    try:
        return role_metadata(path).get("general.architecture") or None
    except Exception:
        return None
