"""Prompt weight syntax for text encoders that do not parse it."""

from pathlib import Path
import re

# Which encoders read weights is ComfyUI's answer (backends/comfy/text_weights.py).
# For the others, plain parentheses stay: those models render requested text literally.

# LoRAs a template loads for its own feature (Ideogram 4.6's magic prompt patches
# only its text encoder); activated as an ordinary LoRA one would also patch the
# image model, so they are not offered or requestable by name.
FEATURE_LORAS = frozenset({"qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"})
_WEIGHT = re.compile(r"\(([^()]*?):\s*(-?\d+(?:\.\d+)?)\s*\)")
MOST_WEIGHT = 5
_ESCAPED = re.compile(r"\\([()\[\]])")


def is_weight(text, number):
    """Whether "(text:number)" is a weight, not a time or a ratio such as 10:30 or 4:3."""
    if "." not in number and text[-1:].isdigit():
        return False
    return abs(float(number)) <= MOST_WEIGHT


def strip_weights(prompt):
    """``prompt`` with "(text:1.5)" weights unwrapped (nested ones too) and escapes removed."""
    if not isinstance(prompt, str):
        return prompt

    def unwrap(match):
        return match.group(1) if is_weight(*match.groups()) else match.group()

    text, previous = prompt, None
    while text != previous:
        previous, text = text, _WEIGHT.sub(unwrap, text)
    return _ESCAPED.sub(r"\1", text)


def user_lora(name):
    """False for a LoRA a template manages itself."""
    return Path(str(name)).name not in FEATURE_LORAS
