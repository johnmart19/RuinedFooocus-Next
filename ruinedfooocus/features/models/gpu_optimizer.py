"""Quantized copies of image checkpoints for the kernels this GPU runs natively.

The native runtime executes INT8 linear layers with dedicated kernels on AMD
(HIP) and NVIDIA devices. `create_int8_copy` writes a second checkpoint whose
large transformer linear weights are stored as INT8 with a per-row scale and a
ConvRot (grouped Hadamard) rotation, the layout those kernels read. Everything
else is copied byte for byte and the original file is never modified.

Quantization changes the numbers: the same seed gives a different image.
Measured on an RX 7900 XTX with
ROCm 10.2 (2026-11-20): Anima 3988 MB to 2216 MB and about 7% faster; JANIMA
5572 MB to 3081 MB, about 6% faster and 2.4 GB less GPU memory in use.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time

from ruinedfooocus.features.models.checkpoint_tools import (
    CHUNK_SIZE,
    _header,
    _stamp,
    _tensors,
    check_weights,
    copy_places,
    format_size,
    publish_copy,
)

SUFFIX = ".int8.safetensors"
FP8_SUFFIX = ".fp8.safetensors"
GROUP_SIZE = 256
MIN_FEATURES = 1024
RECORD = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP_SIZE}
FP8_RECORD = {"format": "float8_e4m3fn"}
FLOAT_DTYPES = {"F16": "float16", "BF16": "bfloat16", "F32": "float32"}
# Only transformer blocks: their attention and MLP projections carry the weight.
BLOCK = re.compile(r"(?:^|\.)(?:[a-z_]*blocks|layers)\.(?:[a-z_]+\.)?\d+\.")
# Embedders, modulation and output layers stay at full precision, as in published files.
KEPT = ("adaln", "modulation", "embed", "emb_in", "final", "norm", "proj_out", "time_")
OTHER_MODELS = ("text_encoders.", "cond_stage_model.", "conditioner.", "first_stage_model.", "vae.")


def eligible(name, tensor):
    """Whether one tensor is a transformer linear weight the INT8 kernels accept."""
    shape = tensor["shape"]
    return (
        name.endswith(".weight")
        and tensor["dtype"] in FLOAT_DTYPES
        and len(shape) == 2
        and min(shape) >= MIN_FEATURES
        and shape[1] % GROUP_SIZE == 0
        and not name.startswith(OTHER_MODELS)
        and BLOCK.search(name) is not None
        and not any(part in name for part in KEPT)
    )


def plan(path):
    """Header-only decision: which layers would change and what the copy would weigh."""
    path = Path(path)
    header, _ = _header(path)
    tensors = _tensors(header)
    names = {name for name, _ in tensors}
    if any(name.endswith(".comfy_quant") for name in names) or "_quantization_metadata" in (
        header.get("__metadata__") or {}
    ):
        raise ValueError("This checkpoint is already quantized. No copy created.")
    if any("input_blocks." in name for name in names):
        raise ValueError(
            "INT8 copies are for transformer image models (Anima, Flux, Qwen and similar). "
            "This is a UNet checkpoint."
        )
    layers = [name for name, tensor in tensors if eligible(name, tensor)]
    if not layers:
        raise ValueError("No transformer linear layers to quantize. No copy created.")
    size = lambda tensor: tensor["data_offsets"][1] - tensor["data_offsets"][0]  # noqa: E731
    before = sum(size(tensor) for _, tensor in tensors)
    record = len(json.dumps(RECORD).encode("utf-8"))
    after = before
    for name in layers:
        tensor = header[name]
        rows, columns = tensor["shape"]
        after += rows * columns + rows * 4 + record - size(tensor)
    return dict(layers=layers, bytes_before=before, bytes_after=after)


def _quantize_int8(raw, tensor):
    import torch

    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

    weight = torch.frombuffer(bytearray(raw), dtype=getattr(torch, FLOAT_DTYPES[tensor["dtype"]]))
    weight = weight.reshape(tensor["shape"]).float()
    # On the CPU: no shared GPU state is touched while the image worker may be busy.
    data, params = TensorWiseINT8Layout.quantize(
        weight, per_channel=True, convrot=True, convrot_groupsize=GROUP_SIZE
    )
    scale = params.scale.float().reshape(-1, 1)
    if tuple(data.shape) != tuple(weight.shape) or scale.shape[0] != weight.shape[0]:
        raise ValueError("The INT8 kernel returned an unexpected layout. Conversion stopped.")
    if not bool(torch.isfinite(scale).all()):
        raise ValueError("A layer has no finite INT8 scale. Conversion stopped.")
    return data.contiguous().numpy().tobytes(), scale.contiguous().numpy().tobytes()


def _quantize_fp8(raw, tensor):
    import torch

    weight = torch.frombuffer(bytearray(raw), dtype=getattr(torch, FLOAT_DTYPES[tensor["dtype"]]))
    weight = weight.reshape(tensor["shape"]).float()
    try:
        from comfy_kitchen.tensor.fp8 import TensorCoreFP8Layout

        data, params = TensorCoreFP8Layout.quantize(weight, dtype=torch.float8_e4m3fn)
        scale = params.scale.float().reshape(())
    except (ImportError, RuntimeError):
        fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
        max_abs = weight.abs().max()
        scale = (max_abs / fp8_max).clamp(min=1e-12).float().reshape(())
        data = (weight / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    if tuple(data.shape) != tuple(weight.shape):
        raise ValueError("The FP8 kernel returned an unexpected layout. Conversion stopped.")
    if not bool(torch.isfinite(scale).all()):
        raise ValueError("A layer has no finite FP8 scale. Conversion stopped.")
    return data.view(
        torch.uint8
    ).contiguous().numpy().tobytes(), scale.contiguous().numpy().tobytes()


@dataclass(frozen=True)
class _Format:
    suffix: str
    label: str
    dtype: str
    record: dict
    quantize: object
    scale_per_row: bool
    note: str = ""


_INT8 = _Format(
    SUFFIX,
    "INT8",
    "I8",
    RECORD,
    _quantize_int8,
    True,
    " The same seed gives a different image with this copy.",
)
_FP8 = _Format(FP8_SUFFIX, "FP8 E4M3FN", "F8_E4M3", FP8_RECORD, _quantize_fp8, False)


def create_int8_copy(
    path, cache_dir, model_info=None, preview=None, progress=lambda fraction, description: None
):
    """Write `<name>.int8.safetensors` beside the source; never replaces a file."""
    return _create_copy(_INT8, path, cache_dir, model_info, preview, progress)


def create_fp8_copy(
    path, cache_dir, model_info=None, preview=None, progress=lambda fraction, description: None
):
    """Write `<name>.fp8.safetensors` beside the source using ComfyUI float8_e4m3fn layout."""
    return _create_copy(_FP8, path, cache_dir, model_info, preview, progress)


def _create_copy(form, path, cache_dir, model_info, preview, progress):
    path, cache_dir = Path(path), Path(cache_dir)
    planned = plan(path)
    places = copy_places(path, form.suffix, cache_dir, preview)
    destination, _, preview_destination = places
    if shutil.disk_usage(path.parent).free < planned["bytes_after"] + CHUNK_SIZE:
        raise ValueError(f"Not enough free disk space for the {form.label.split()[0]} copy.")
    before = _stamp(path)
    checked = check_weights(path, progress)
    if checked["invalid"]:
        raise ValueError("Checkpoint contains NaN/Inf weights. Conversion stopped.")
    header, source_offset = _header(path)
    chosen = set(planned["layers"])
    record = json.dumps(form.record).encode("utf-8")
    converted, position = {}, 0

    def place(name, dtype, shape, size):
        nonlocal position
        converted[name] = dict(dtype=dtype, shape=shape, data_offsets=[position, position + size])
        position += size

    for name, tensor in _tensors(header):
        if name in chosen:
            rows, columns = tensor["shape"]
            prefix = name[: -len("weight")]
            scales = [rows, 1] if form.scale_per_row else []
            place(name, form.dtype, [rows, columns], rows * columns)
            place(prefix + "weight_scale", "F32", scales, 4 * (rows if scales else 1))
            place(prefix + "comfy_quant", "U8", [len(record)], len(record))
        else:
            start, end = tensor["data_offsets"]
            place(name, tensor["dtype"], tensor["shape"], end - start)
    layout = "INT8 ConvRot with per-row" if form.scale_per_row else "FP8 E4M3FN with per-tensor"
    converted["__metadata__"] = (header.get("__metadata__") or {}) | {
        "rf.source_sha256": checked["sha256"],
        "rf.source_name": path.name,
        "rf.conversion": f"{layout} scale for {len(chosen)} linear layers; other tensors preserved",
    }
    encoded = json.dumps(converted, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    written = 8 + len(encoded) + position
    started = time.monotonic()
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(prefix=".checkpoint-", dir=path.parent) as directory,
        TemporaryDirectory(prefix=".checkpoint-", dir=cache_dir) as cache_temporary,
    ):
        temporary = Path(directory) / "weights.tmp"
        digest = hashlib.sha256()
        with path.open("rb") as source, temporary.open("wb") as output:

            def write(raw):
                output.write(raw)
                digest.update(raw)

            write(len(encoded).to_bytes(8, "little") + encoded)
            for name, tensor in _tensors(header):
                start, end = tensor["data_offsets"]
                source.seek(source_offset + start)
                if name in chosen:
                    raw = source.read(end - start)
                    if len(raw) != end - start:
                        raise ValueError("Checkpoint was truncated during conversion.")
                    data, scale = form.quantize(raw, tensor)
                    write(data)
                    write(scale)
                    write(record)
                else:
                    remaining = end - start
                    while remaining:
                        raw = source.read(min(CHUNK_SIZE, remaining))
                        if not raw:
                            raise ValueError("Checkpoint was truncated during conversion.")
                        remaining -= len(raw)
                        write(raw)
                progress(source.tell() / before[0], f"Writing {form.label.split()[0]} copy")
            output.flush()
            os.fsync(output.fileno())
        if temporary.stat().st_size != written:
            raise ValueError("File verification failed. Conversion stopped.")
        from safetensors import safe_open

        with safe_open(temporary, framework="pt", device="cpu"):
            pass
        if _stamp(path) != before:
            raise ValueError("Checkpoint changed during conversion; try again.")
        publish_copy(
            temporary,
            places,
            cache_temporary,
            path,
            (checked["sha256"], digest.hexdigest()),
            model_info,
            preview,
        )
    saved = max(0, planned["bytes_before"] - written)
    return dict(
        path=destination,
        preview=preview_destination,
        layers=len(chosen),
        message=f"Created {destination.name} in {time.monotonic() - started:.0f} s. "
        f"{len(chosen)} linear layers stored as {form.label}, saving {format_size(saved)}. "
        f"Original retained.{form.note}",
    )
