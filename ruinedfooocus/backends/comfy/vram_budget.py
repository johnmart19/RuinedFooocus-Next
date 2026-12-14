"""Keep ComfyUI inside the VRAM the GPU really has free.

On Windows, ROCm's ``mem_get_info`` reports the card as nearly empty even while the
desktop, browsers and games hold gigabytes of dedicated VRAM. ComfyUI then loads as
if it owned the whole card, and the AMD driver pages the overflow into shared system
RAM instead of failing, which makes sampling several times slower.

Before each run RF reads Windows' own per-process GPU memory counters (PDH,
``\\GPU Process Memory(*)\\Dedicated Usage``), sums what other processes hold on the
busiest adapter and gives that, plus a margin, to ComfyUI as its reserve for other
applications: ``EXTRA_RESERVED_VRAM`` for the legacy loader and the simple headroom
of the DynamicVRAM controller. ComfyUI's own loader then unloads idle models or
keeps part of a model in system RAM under its control instead of the driver paging.
A ``--reserve-vram`` given on the command line always wins.
"""

import ctypes
import logging
import os
import platform
import re

MARGIN = 512 * 1024 * 1024
COUNTER = "\\GPU Process Memory(*)\\Dedicated Usage"
_INSTANCE = re.compile(r"pid_(\d+)_luid_(0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_phys_(\d+)")
_default = {}


class _Value(ctypes.Structure):
    _fields_ = [("status", ctypes.c_ulong), ("value", ctypes.c_longlong)]


class _Item(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("value", _Value)]


def _counter_items():
    """[(instance name, bytes)] for COUNTER, or None where PDH is unavailable."""
    if platform.system() != "Windows":
        return None
    pdh = ctypes.WinDLL("pdh.dll")
    query, counter = ctypes.c_void_p(), ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)):
        return None
    try:
        if pdh.PdhAddEnglishCounterW(query, COUNTER, None, ctypes.byref(counter)):
            return None
        if pdh.PdhCollectQueryData(query):
            return None
        size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
        PDH_FMT_LARGE = 0x00000400
        pdh.PdhGetFormattedCounterArrayW(
            counter, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), None
        )
        if not size.value:
            return []
        buffer = ctypes.create_string_buffer(size.value)
        if pdh.PdhGetFormattedCounterArrayW(
            counter, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), buffer
        ):
            return None
        items = ctypes.cast(buffer, ctypes.POINTER(_Item * count.value)).contents
        return [(item.name, int(item.value.value)) for item in items if item.value.status == 0]
    finally:
        pdh.PdhCloseQuery(query)


def external_dedicated_bytes(items=None, own_pid=None):
    """Dedicated VRAM other processes hold on the busiest adapter, or None if unknown."""
    try:
        items = _counter_items() if items is None else items
    except (OSError, AttributeError, ValueError):
        return None
    if items is None:
        return None
    own_pid = os.getpid() if own_pid is None else own_pid
    by_adapter, others = {}, {}
    for name, value in items:
        match = _INSTANCE.search(name or "")
        if not match:
            continue
        pid, adapter = int(match.group(1)), match.group(2)
        by_adapter[adapter] = by_adapter.get(adapter, 0) + value
        if pid != own_pid:
            others[adapter] = others.get(adapter, 0) + value
    if not by_adapter:
        return None
    busiest = max(by_adapter, key=by_adapter.get)
    return others.get(busiest, 0)


def _margin(management, aimdo_enabled):
    """Extra VRAM headroom kept free beyond external processes' dedicated usage."""
    if not (
        aimdo_enabled
        and platform.system() == "Windows"
        and callable(getattr(management, "is_amd", None))
        and management.is_amd()
    ):
        return MARGIN
    # On Windows ROCm, VBAR eviction returns pages to a HIP VMM pool that PyTorch's
    # hipMalloc cannot reuse, and unhooked ROCm runtime state sits outside aimdo's count.
    total_vram = 0
    if callable(getattr(management, "get_total_memory", None)):
        try:
            total_vram = int(management.get_total_memory() or 0)
        except Exception:
            total_vram = 0
    if total_vram <= 0:
        return MARGIN
    return min(4 * 1024**3, max(MARGIN, total_vram // 6))


# Room left for the ROCm runtime and driver beside PyTorch's own allocations.
ALLOCATOR_MARGIN = 256 * 1024 * 1024


def _cap_allocator(management, external):
    """Make PyTorch raise out-of-memory instead of the AMD Windows driver paging.

    ComfyUI falls back to tiled VAE passes (and other smaller paths) when an
    allocation fails, but on Windows the AMD driver pages an over-commit into shared
    system RAM instead: a whole-clip VAE pass inside a node (SeedVR2 video decode,
    VOID's conditioning encode) then maps tens of GB of RAM. Capping PyTorch's
    allocator at the VRAM other processes leave free turns that into an
    out-of-memory error ComfyUI handles."""
    if platform.system() != "Windows" or not (
        callable(getattr(management, "is_amd", None)) and management.is_amd()
    ):
        return
    try:
        import torch

        device = management.get_torch_device()
        total = torch.cuda.get_device_properties(device).total_memory
        allowed = max(0.5, min(1.0, (total - external - ALLOCATOR_MARGIN) / total))
        torch.cuda.set_per_process_memory_fraction(allowed, device)
    except Exception as error:  # Without the cap the driver's paging still works.
        logging.debug("PyTorch allocator cap unchanged: %s", error)


def apply(external=None):
    """Set ComfyUI's reserve to what other processes hold now; returns it in bytes."""
    from comfy.cli_args import args
    import comfy.model_management as management

    if args.reserve_vram is not None or args.cpu:
        return None
    external = external_dedicated_bytes() if external is None else external
    if external is None:
        return None
    try:
        import comfy.memory_management as memory

        aimdo_enabled = bool(getattr(memory, "aimdo_enabled", False))
    except Exception:
        aimdo_enabled = False
    default = _default.setdefault("legacy", management.EXTRA_RESERVED_VRAM)
    margin = _margin(management, aimdo_enabled)
    reserve = max(default, int(external) + margin)
    management.EXTRA_RESERVED_VRAM = reserve
    _cap_allocator(management, int(external))
    if aimdo_enabled:
        try:
            import comfy_aimdo.control as control

            control.set_simple_vram_headroom(reserve)
        except Exception as error:  # The legacy reserve above still applies.
            logging.debug("DynamicVRAM headroom unchanged: %s", error)
    return reserve
