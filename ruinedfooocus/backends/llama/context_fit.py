"""Auto context: the largest context a chat model can hold in the free VRAM.

llama.cpp's own --fit cannot size it here: it gives up when tensor overrides are
set (Qwen4 keeps its lookup table in RAM with one), and -c 0 asks for the model's
whole trained context (1M tokens for Qwen4 and Muse). So RF reads the model's
header: only layers that keep a full KV cache grow with the context (recurrent
layers keep a fixed state, sliding-window layers a fixed window), each costing
KV heads x (key + value length) x the cache type's bytes per token.

Measured check: Qwen4-35B-A3B keeps full KV in 10 of 41 layers, 2 KV heads of
256 + 256: 20 KiB per token at f16, which matches the 160 MiB llama.cpp reports
for 8192 tokens.
"""

from pathlib import Path

# Bytes per cached value of the types Settings offers: f16, and llama.cpp's q8_0 / q4_0
# blocks (34 and 18 bytes per 32 values).
_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
MIN_CONTEXT = 4096
# Room for an image job is left only while at least this much context remains (more for
# a longer chat): a model too big to sit beside one (Qwen4, 19.5 GB) unloads for
# images as before. gpt-oss (11.5 GB) keeps 13-16K on a 24 GB card.
IMAGE_ROOM_MIN_CONTEXT = 8192
RESERVE = 0.5 * 1024**3  # llama.cpp's working buffers beside weights and cache.
VOICE_RESERVE = 0.5 * 1024**3  # What a loaded chat model really took beyond both.
STEP = 1024
MIB = 1024**2


def kv_shape(path):
    """(bytes per token per byte-of-value, fixed values, trained context) from a GGUF
    header: the KV values one token adds, and those of sliding windows (fixed)."""
    from ruinedfooocus.features.models.gguf_metadata import (
        read_numeric_values,
        read_scalar_strings,
    )

    architecture = read_scalar_strings(path, {"general.architecture"}).get("general.architecture")
    if not architecture:
        return None
    keys = {
        name: f"{architecture}.{name}"
        for name in (
            "block_count",
            "context_length",
            "embedding_length",
            "attention.head_count",
            "attention.head_count_kv",
            "attention.key_length",
            "attention.value_length",
            "attention.recurrent_layers",
            "attention.sliding_window_pattern",
            "attention.sliding_window",
            "full_attention_interval",
        )
    }
    found = read_numeric_values(path, keys.values())
    value = {name: found.get(key) for name, key in keys.items()}
    layers = value["block_count"]
    if not layers:
        return None
    heads = value["attention.head_count"] or 1
    head_dim = (value["embedding_length"] or 0) // (heads if isinstance(heads, int) else 1)
    key_len = value["attention.key_length"] or head_dim
    value_len = value["attention.value_length"] or head_dim

    def per_layer(name, default):
        item = value[name]
        if isinstance(item, list):
            return [item[i] if i < len(item) else default for i in range(layers)]
        return [default if item is None else item] * layers

    kv_heads = per_layer("attention.head_count_kv", heads if isinstance(heads, int) else 1)
    recurrent = per_layer("attention.recurrent_layers", 0)
    sliding = per_layer("attention.sliding_window_pattern", 0)
    interval = value["full_attention_interval"]
    if value["attention.recurrent_layers"] is None and interval:
        # Hybrid models that only name the period: every interval-th layer attends.
        recurrent = [0 if (i + 1) % interval == 0 else 1 for i in range(layers)]
    window = value["attention.sliding_window"] or 0
    growing = fixed = 0
    for heads_kv, is_recurrent, is_sliding in zip(kv_heads, recurrent, sliding, strict=True):
        if is_recurrent or not heads_kv:
            continue
        values = heads_kv * (key_len + value_len)
        if is_sliding and window:
            fixed += values * window
        else:
            growing += values
    return growing, fixed, value["context_length"] or 0


def auto_context(
    model,
    *,
    free_bytes,
    weight_bytes,
    kv_type="f16",
    margin_mb=768,
    image_bytes=0,
    keep_context=0,
    voice_bytes=(),
):
    """The largest context (a multiple of 1024, at least 4096, at most the model's
    trained one) whose KV cache fits ``free_bytes`` after the weights, llama.cpp's
    working buffers and the margin, and ``image_bytes`` for an image job when that
    still leaves IMAGE_ROOM_MIN_CONTEXT and ``keep_context``. Returns (context, facts for the log)."""
    shape = kv_shape(model)
    if shape is None or free_bytes is None:
        return None, {"reason": "unknown model layout or free VRAM"}
    growing, fixed, trained = shape
    per_value = _BYTES.get(kv_type, _BYTES["f16"])
    per_token = growing * per_value
    # llama.cpp's compute buffers: about 0.35 GB for Qwen4-35B-A3B with its projector
    # on Vulkan (21.0 GB used: 19.5 GB weights, 0.9 GB projector, 0.2 GB KV). 0.75
    # GiB left 1.5 GB unused after loading, so 0.5 GiB; the margin covers the rest.
    reserve = int(RESERVE) + int(margin_mb * MIB)
    room = free_bytes - weight_bytes - reserve - fixed * per_value
    image_room = 0
    if image_bytes and per_token > 0:
        wanted = max(IMAGE_ROOM_MIN_CONTEXT, keep_context)
        wanted = min(wanted, trained or wanted)
        if room - image_bytes >= wanted * per_token:
            image_room, room = image_bytes, room - image_bytes
    voice_room = 0
    if any(voice_bytes) and per_token > 0 and not image_room:
        # Both voice models, else one at a time. They are checked against the free VRAM
        # again before they load, so most of the reserve counts for them: speech is then
        # recognised on the GPU (0.5 s) beside Qwen4, not on the CPU (10 s).
        slack = max(0, reserve - VOICE_RESERVE)
        wanted = min(max(IMAGE_ROOM_MIN_CONTEXT, keep_context), trained or 1 << 40)
        for size in voice_bytes:
            left = min(room, room + slack - size)
            if left >= wanted * per_token:
                voice_room, room = size, left
                break
    if per_token <= 0:
        context = trained or MIN_CONTEXT
    else:
        context = int(room // per_token) if room > 0 else 0
    if trained:
        context = min(context, trained)
    context = max(MIN_CONTEXT, context // STEP * STEP)
    return context, {
        "kv_bytes_per_token": round(per_token),
        "trained_context": trained,
        "free_mib": round(free_bytes / MIB),
        "weights_mib": round(weight_bytes / MIB),
        "reserve_mib": round(reserve / MIB),
        "image_room_mib": round(image_room / MIB),
        "image_room_wanted_mib": round((image_bytes or 0) / MIB),
        "voice_room_mib": round(voice_room / MIB),
        "voice_room_wanted_mib": round(max(voice_bytes, default=0) / MIB),
    }


def needed_bytes(model, weight_bytes, context, kv_type="f16", margin_mb=768):
    """VRAM a chat model needs at ``context`` tokens: weights, cache and buffers."""
    shape = kv_shape(model)
    per_token = shape[0] * _BYTES.get(kv_type, _BYTES["f16"]) if shape else 0
    fixed = shape[1] * _BYTES.get(kv_type, _BYTES["f16"]) if shape else 0
    return int(weight_bytes + per_token * context + fixed + RESERVE + margin_mb * MIB)


def gpu_weight_bytes(model, extra=()):
    """Bytes that go to VRAM: every split part except one holding only a lookup table
    kept in RAM, plus the projector and drafter files."""
    from ruinedfooocus.features.chat import gguf_split
    from ruinedfooocus.features.chat.draft_models import lookup_table_arguments

    model = Path(model)
    parts = gguf_split.part_names(model.name)
    if len(parts) > 1 and lookup_table_arguments(model.parent / parts[0]):
        parts = parts[:1]
    total = 0
    for path in [model.parent / part for part in parts] + [Path(item) for item in extra if item]:
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return total


def expert_bytes_by_layer(model):
    """{layer: bytes of its MoE expert tensors (``*_exps``)} over every split part;
    empty for a dense model or an unreadable header. Reads only headers."""
    import math
    import re

    from gguf.constants import GGML_QUANT_SIZES

    from ruinedfooocus.features.chat import gguf_split
    from ruinedfooocus.features.models.gguf_metadata import read_gguf_header

    model = Path(model)
    layers = {}
    for part in gguf_split.part_names(model.name):
        try:
            header, _ = read_gguf_header(model.parent / part, include_storage=True)
        except Exception:
            return {}
        for name, facts in header.items():
            match = re.match(r"blk\.(\d+)\..*_exps\b", name)
            if not match or not isinstance(facts, dict):
                continue
            block, width = GGML_QUANT_SIZES[facts["gguf_type"]]
            size = math.prod(facts["storage_shape"]) * width // block
            layers[int(match.group(1))] = layers.get(int(match.group(1)), 0) + size
    return layers


def cpu_expert_layers(model, deficit_bytes):
    """How many leading layers' experts llama.cpp's --n-cpu-moe must keep in RAM to
    free ``deficit_bytes`` of VRAM, and the bytes that moves; (0, 0) when nothing is
    needed or the model has no experts. Experts are the bulk of a MoE model and only
    a few run per token, so this costs far less speed than the driver paging the
    model to shared memory (Windows does that instead of failing)."""
    if deficit_bytes <= 0:
        return 0, 0
    layers = expert_bytes_by_layer(model)
    moved = count = 0
    for layer in sorted(layers):
        if moved >= deficit_bytes:
            break
        moved += layers[layer]
        count = layer + 1
    return (count, moved) if moved else (0, 0)
