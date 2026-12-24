"""Weights from model files: read ahead of time, and quickly from RAM to the card.

RF lets weights come from the system's file cache (comfy_compat.through_file_cache). For a
file that is not in it yet, the system fetches small pieces, each when it is needed: an NVMe
disk gave 0.6 GB a second instead of 3. Reading ahead on two threads fills the cache first.

From the cache a weight goes to the card through four small pinned buffers (``to_card``).
Copying from the mapped file made the system set up every 4 KB page of it, each time a
model came back: 2 GB a second instead of 9.
"""

import logging
import os
import threading
import time
import weakref
from pathlib import Path

BLOCK = 16 * 1024**2
READERS = 2
# Smaller files are there at once.
SMALLEST = 256 * 1024**2
# A piece that comes faster than this was in RAM already (a disk gives 1-7 GB a second).
IN_RAM = 5 * 1024**3
PROBE = 4 * 1024**2
_reading: set[str] = set()
_lock = threading.Lock()


def in_ram(path, size) -> bool:
    """Whether the file's beginning, middle and end come from RAM."""
    buffer = bytearray(PROBE)
    with open(path, "rb", buffering=0) as stream:
        for part in (0.05, 0.5, 0.95):
            stream.seek(int(size * part) // PROBE * PROBE)
            began = time.perf_counter()
            read = stream.readinto(buffer)
            if read and read / max(1e-9, time.perf_counter() - began) < IN_RAM:
                return False
    return True


def _room(size) -> bool:
    import psutil

    from ruinedfooocus.app.warm_start import KEEP_FREE

    memory = psutil.virtual_memory()
    return memory.available - size >= memory.total * KEEP_FREE


def _read(path, size, first):
    """Every READERS-th block of the file, from ``first`` on."""
    buffer = bytearray(BLOCK)
    with open(path, "rb", buffering=0) as stream:
        for start in range(first * BLOCK, size, READERS * BLOCK):
            stream.seek(start)
            stream.readinto(buffer)


def start(path) -> list[threading.Thread]:
    """Begin reading ``path``; no threads when it is small, in RAM or finds no room."""
    path = str(path)
    try:
        size = os.path.getsize(path)
        if size < SMALLEST or not _room(size):
            return []
        with _lock:
            if path in _reading:
                return []
            _reading.add(path)
    except OSError:
        return []
    left = [READERS]

    def work(first):
        try:
            _read(path, size, first)
        except Exception as error:  # ComfyUI reads the file itself then.
            logging.debug("%s was not read ahead: %s", Path(path).name, error)
        finally:
            with _lock:
                left[0] -= 1
                if not left[0]:
                    _reading.discard(path)

    try:
        cached = in_ram(path, size)
    except OSError:
        cached = True
    if cached:
        with _lock:
            _reading.discard(path)
        return []
    threads = [
        threading.Thread(target=work, args=(first,), daemon=True, name="model-read-ahead")
        for first in range(READERS)
    ]
    for thread in threads:
        thread.start()
    return threads


# Pinned RAM for the way to the card: 16 MB in all, too little to disturb the desktop.
PIECE = 4 * 1024**2
PIECES = 4
# A smaller weight is not worth the waiting for its buffer.
SMALLEST_WEIGHT = 256 * 1024
_ring: list = []
_ring_lock = threading.Lock()


def _pieces():
    """The pinned buffers as [tensor, its memory, the copy that still reads it]."""
    if not _ring:
        import torch

        for _ in range(PIECES):
            buffer = torch.empty(PIECE, dtype=torch.uint8).pin_memory()
            _ring.append([buffer, memoryview(buffer.numpy()), None])
    return _ring


def to_card(tensor, target) -> bool:
    """Copy a whole weight of a model file to ``target`` on the card, on the current stream.
    False when it is no such weight: ComfyUI copies it itself then."""
    import torch

    storage = tensor.untyped_storage()
    info = getattr(storage, "_comfy_tensor_file_slice", None)
    source = (getattr(storage, "_comfy_tensor_mmap_refs", None) or [None])[0]
    path = getattr(source, "rf_path", None)
    if info is None or path is None:
        return False
    size = tensor.numel() * tensor.element_size()
    if (
        size < SMALLEST_WEIGHT
        or size != info.size
        or tensor.storage_offset() != 0
        or not tensor.is_contiguous()
        or not target.is_contiguous()
        or target.numel() * target.element_size() != size
    ):
        return False
    card = target.reshape(-1).view(torch.uint8)
    stream = torch.cuda.current_stream(target.device)
    with _ring_lock:
        ring = _pieces()
        if getattr(source, "rf_file", None) is None:
            source.rf_file = open(path, "rb", buffering=0)  # noqa: SIM115 - kept with it
            weakref.finalize(source, source.rf_file.close)
        source.rf_file.seek(info.offset)
        for number, start in enumerate(range(0, size, PIECE)):
            piece = ring[number % PIECES]
            if piece[2] is not None:
                piece[2].synchronize()
            length = min(PIECE, size - start)
            read = 0
            while read < length:
                got = source.rf_file.readinto(piece[1][read:length])
                if not got:
                    raise OSError(f"{Path(path).name} ended early: it may be damaged.")
                read += got
            card[start : start + length].copy_(piece[0][:length], non_blocking=True)
            piece[2] = stream.record_event()
    return True


def _remember_path(loaded, path):
    """Note the file on its mapping, which every weight of it refers to."""
    state = loaded[0] if isinstance(loaded, tuple) else loaded
    for value in state.values() if isinstance(state, dict) else ():
        refs = (
            getattr(value.untyped_storage(), "_comfy_tensor_mmap_refs", None)
            if hasattr(value, "untyped_storage")
            else None
        )
        if refs:
            refs[0].rf_path = str(path)
            return


def install() -> bool:
    """Read ahead each model file ComfyUI opens, where weights come from the file cache."""
    import comfy.memory_management as memory
    import comfy.utils

    if not getattr(memory.read_tensor_file_slice_into, "_rf_cached", False):
        return False
    load = comfy.utils.load_torch_file
    if getattr(load, "_rf_ahead", False):
        return True

    def load_torch_file(ckpt, *args, **kwargs):
        start(ckpt)
        loaded = load(ckpt, *args, **kwargs)
        _remember_path(loaded, ckpt)
        return loaded

    load_torch_file._rf_ahead = True
    comfy.utils.load_torch_file = load_torch_file
    return True
