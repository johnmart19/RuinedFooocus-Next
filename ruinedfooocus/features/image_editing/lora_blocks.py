"""LoRAs trained on a model with fewer transformer blocks than the one they run on.

Anima's 2.9B (40 blocks) and 3.8B (52 blocks) models were grown from the 28-block
base by inserting blocks; a base LoRA's block i belongs at a fixed new index there
(the published ComfyUI-Anima29-LegacyLoRA maps). Applied without the map, ComfyUI
patches blocks 0-27 of the bigger model: plain LoRAs drift, DoRA ones (which
rescale to trained magnitudes) wreck the image. Inserted blocks stay unpatched.
"""

import re

MAP_28_TO_40 = {
    0: 0, 1: 1, 2: 3, 3: 4, 4: 6, 5: 7, 6: 9, 7: 10, 8: 12, 9: 13, 10: 15, 11: 16, 12: 18,
    13: 19, 14: 20, 15: 22, 16: 23, 17: 25, 18: 26, 19: 28, 20: 29, 21: 31, 22: 32, 23: 34,
    24: 35, 25: 37, 26: 38, 27: 39,
}  # fmt: skip
INSERTED_52 = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47)
MAP_40_TO_52 = dict(enumerate(i for i in range(52) if i not in INSERTED_52))
MAPS = {
    (28, 40): MAP_28_TO_40,
    (40, 52): MAP_40_TO_52,
    (28, 52): {old: MAP_40_TO_52[mid] for old, mid in MAP_28_TO_40.items()},
}

_MODEL_BLOCK = re.compile(r"(?:^|\.)blocks\.(\d+)\.")
_LORA_BLOCK = re.compile(r"(lora_unet_blocks_|(?:^|\.)blocks\.)(\d+)([._])")


def model_blocks(keys):
    """Transformer block count of a DiT checkpoint's keys (net.blocks.N...)."""
    found = {int(m.group(1)) for key in keys for m in [_MODEL_BLOCK.search(key)] if m}
    return max(found) + 1 if found else 0


def lora_blocks(keys):
    found = {
        int(m.group(2))
        for key in keys
        if "llm_adapter" not in key.casefold()
        for m in [_LORA_BLOCK.search(key)]
        if m
    }
    return max(found) + 1 if found else 0


def patch_blocks(keys):
    """Block count an Anima control or inpaint patch (LLLite) was made for."""
    found = [int(m[1]) for key in keys if (m := re.match(r"lllite_dit_blocks_(\d+)_", key))]
    return max(found) + 1 if found else 0


def block_map(lora_count, model_count):
    """The index map for this pair, None when none is needed or known."""
    if not lora_count or not model_count or lora_count == model_count:
        return None
    return MAPS.get((lora_count, model_count))


def remap(state_dict, mapping):
    """The LoRA's tensors with block indices moved per ``mapping``."""

    def rename(key):
        if "llm_adapter" in key.casefold():
            return key  # Anima's text adapter has blocks of its own: unchanged.
        match = _LORA_BLOCK.search(key)
        if not match or int(match.group(2)) not in mapping:
            return key
        return key[: match.start(2)] + str(mapping[int(match.group(2))]) + key[match.end(2) :]

    return {rename(key): value for key, value in state_dict.items()}
