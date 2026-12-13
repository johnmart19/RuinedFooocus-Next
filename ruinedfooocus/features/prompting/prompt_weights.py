"""Prompt weight syntax for text encoders that do not parse it."""

from pathlib import Path
import re

# ComfyUI classes whose text encoder reads "(open hand:1.5)" and "\\(" as literal
# characters (Ideogram 4.6's Qwen3-VL chat template). Plain parentheses stay,
# since these models render requested text literally.
LITERAL_TEXT_CLASSES = frozenset({"Ideogram46"})
# LoRAs a template loads for its own feature (Ideogram 4.6's magic prompt patches
# only its text encoder); activated as an ordinary LoRA one would also patch the
# image model, so they are not offered or requestable by name.
FEATURE_LORAS = frozenset({"qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"})
_WEIGHT = re.compile(r"\(([^()]*?):\s*-?\d+(?:\.\d+)?\s*\)")
_ESCAPED = re.compile(r"\\([()\[\]])")


def strip_weights(prompt):
    """``prompt`` with "(text:1.5)" weights unwrapped (nested ones too) and escapes removed."""
    if not isinstance(prompt, str):
        return prompt
    text, previous = prompt, None
    while text != previous:
        previous, text = text, _WEIGHT.sub(r"\1", text)
    return _ESCAPED.sub(r"\1", text)


def user_lora(name):
    """False for a LoRA a template manages itself."""
    return Path(str(name)).name not in FEATURE_LORAS
