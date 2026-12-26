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
import threading

MARGIN = 512 * 1024 * 1024
COUNTER = "\\GPU Process Memory(*)\\Dedicated Usage"
# Integrated GPUs keep almost everything in shared system memory.
SHARED_COUNTER = "\\GPU Process Memory(*)\\Shared Usage"
# Below this much dedicated memory an adapter is treated as integrated (Intel Iris Xe
# reports 128 MB): its working memory is the shared budget Windows gives it.
INTEGRATED_DEDICATED_LIMIT = 1024**3
_INSTANCE = re.compile(r"pid_(\d+)_luid_(0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_phys_(\d+)")
_default = {}


class _Value(ctypes.Structure):
    _fields_ = [("status", ctypes.c_ulong), ("value", ctypes.c_longlong)]


class _Item(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("value", _Value)]


class _Luid(ctypes.Structure):
    _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_long)]


class _AdapterDesc1(ctypes.Structure):
    _fields_ = [
        ("description", ctypes.c_wchar * 128),
        ("vendor_id", ctypes.c_uint),
        ("device_id", ctypes.c_uint),
        ("subsys_id", ctypes.c_uint),
        ("revision", ctypes.c_uint),
        ("dedicated_video", ctypes.c_size_t),
        ("dedicated_system", ctypes.c_size_t),
        ("shared_system", ctypes.c_size_t),
        ("luid", _Luid),
        ("flags", ctypes.c_uint),
    ]


class _Guid(ctypes.Structure):
    _fields_ = [
        ("data1", ctypes.c_ulong),
        ("data2", ctypes.c_ushort),
        ("data3", ctypes.c_ushort),
        ("data4", ctypes.c_ubyte * 8),
    ]


# IID_IDXGIFactory1 {770aae78-f26f-4dba-a829-253c83d1b387}
_IID_FACTORY1 = _Guid(
    0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87)
)
_DXGI_SOFTWARE = 2


def _com_call(pointer, index, restype, *argtypes):
    """Method ``index`` of the COM object at ``pointer`` (vtable order)."""
    vtable = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    prototype = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return lambda *args: prototype(vtable[index])(pointer, *args)


def adapter_memory():
    """{counter LUID: memory facts} for each hardware adapter, from DXGI; {} elsewhere.

    ``total`` is what the GPU can use: dedicated VRAM, or for an integrated GPU the
    shared system memory Windows lets it address. The key matches the
    ``luid_0x..._0x...`` part of the GPU performance-counter instance names.
    """
    if platform.system() != "Windows":
        return {}
    factory = ctypes.c_void_p()
    dxgi = ctypes.WinDLL("dxgi.dll")
    if dxgi.CreateDXGIFactory1(ctypes.byref(_IID_FACTORY1), ctypes.byref(factory)) or not factory:
        return {}
    adapters = {}
    try:
        for index in range(16):
            adapter = ctypes.c_void_p()
            # IDXGIFactory1::EnumAdapters1 is vtable slot 12; DXGI_ERROR_NOT_FOUND ends.
            if _com_call(factory, 12, ctypes.c_long, ctypes.c_uint, ctypes.c_void_p)(
                index, ctypes.byref(adapter)
            ):
                break
            try:
                desc = _AdapterDesc1()
                # IDXGIAdapter1::GetDesc1 is vtable slot 10.
                if _com_call(adapter, 10, ctypes.c_long, ctypes.c_void_p)(ctypes.byref(desc)):
                    continue
                if desc.flags & _DXGI_SOFTWARE:
                    continue
                integrated = desc.dedicated_video < INTEGRATED_DEDICATED_LIMIT
                luid = f"0x{desc.luid.high & 0xFFFFFFFF:08x}_0x{desc.luid.low:08x}"
                adapters[luid] = {
                    "name": desc.description,
                    "integrated": integrated,
                    "dedicated": int(desc.dedicated_video),
                    "shared": int(desc.shared_system),
                    "total": int(
                        desc.dedicated_video + desc.shared_system
                        if integrated
                        else desc.dedicated_video
                    ),
                }
            finally:
                _com_call(adapter, 2, ctypes.c_ulong)()  # IUnknown::Release
    finally:
        _com_call(factory, 2, ctypes.c_ulong)()
    return adapters


def _counter_items(counter_path=COUNTER):
    """[(instance name, bytes)] for a GPU memory counter, or None where PDH is unavailable."""
    if platform.system() != "Windows":
        return None
    pdh = ctypes.WinDLL("pdh.dll")
    query, counter = ctypes.c_void_p(), ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)):
        return None
    try:
        if pdh.PdhAddEnglishCounterW(query, counter_path, None, ctypes.byref(counter)):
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
    total_vram = _card_bytes(management)
    if total_vram <= 0:
        return MARGIN
    return min(4 * 1024**3, max(MARGIN, total_vram // 6))


LEAST_CEILING = 0.05
_ceiling = {}


def working_memory():
    """The bytes PyTorch may use now, or None when they are not limited."""
    return _ceiling.get("bytes")


def ceiling_margin(total):
    """What stays free on a card of this size: the desktop, browsers and videos need new
    memory all the time. With 23.3 of 24 GB in use Windows was a slideshow, at 21.6 smooth."""
    return int(min(1.5 * 1024**3, max(0.5 * 1024**3, total / 12)))


def limit_working_memory(management, external):
    """Let PyTorch take only what the card really has free; returns the share of the card.

    The driver on Windows never refuses memory: beyond the card it hands out system RAM,
    forty times slower. As little as 0.4 GB of working memory there made every step eight
    times longer and froze the desktop for a second at a time. At a ceiling PyTorch first
    gives back what it only keeps for later, and then fails cleanly. Weights are not
    affected: ComfyUI streams them from RAM, which costs tenths of a second."""
    import torch

    device = management.get_torch_device()
    if platform.system() != "Windows" or getattr(device, "type", "") != "cuda":
        return None
    total = int(torch.cuda.get_device_properties(device).total_memory)
    if torch.cuda.device_count() > 1 or not torch.version.hip:
        # ``external`` is the busiest card's; this one may be another and empty.
        free, _ = torch.cuda.mem_get_info(device)
        here = total - int(free) - int(torch.cuda.memory_reserved(device))
        external = min(int(external), max(0, here))
    share = min(1.0, max(LEAST_CEILING, (total - int(external) - ceiling_margin(total)) / total))
    torch.cuda.set_per_process_memory_fraction(share, device)
    _ceiling["bytes"] = int(share * total)
    return share


def _card_bytes(management):
    try:
        return int(management.get_total_memory() or 0)
    except Exception:  # Unknown: no extra room is worked out.
        return 0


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
    from ruinedfooocus.app import game_watch

    # A game loads more as it goes on: room for that is not RF's to fill.
    external = int(external) + game_watch.room(_card_bytes(management))
    default = _default.setdefault("legacy", management.EXTRA_RESERVED_VRAM)
    margin = _margin(management, aimdo_enabled)
    reserve = max(default, int(external) + margin)
    management.EXTRA_RESERVED_VRAM = reserve
    try:
        limit_working_memory(management, external)
    except Exception as error:  # An older PyTorch or a device without the setting.
        logging.debug("Working memory is not limited: %s", error)
    if aimdo_enabled:
        try:
            import comfy_aimdo.control as control

            control.set_simple_vram_headroom(reserve)
        except Exception as error:  # The legacy reserve above still applies.
            logging.debug("DynamicVRAM headroom unchanged: %s", error)
    return reserve


class Watch:
    """Keep the reserve current while a workflow runs.

    A game or a browser that opens during a run takes memory RF counted as free. The driver
    then pages to system RAM and the whole desktop stutters until the run ends. Measuring
    again each second lets ComfyUI give that memory back at its next step."""

    INTERVAL = 1.0
    CHANGE = 256 * 1024 * 1024

    def __init__(self):
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        self.reserve = apply()
        if self.reserve is not None and platform.system() == "Windows":
            self._thread = threading.Thread(target=self._run, name="rf-vram-watch", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(self.INTERVAL):
            try:
                self.step()
            except Exception as error:  # Measuring never ends a run.
                logging.debug("GPU memory was not measured: %s", error)
                return

    def step(self, external=None):
        """Measure once; only a real change is passed on."""
        external = external_dedicated_bytes() if external is None else external
        if external is None:
            return
        if self._external is None or abs(external - self._external) >= self.CHANGE:
            self._external, self.reserve = external, apply(external)

    _external = None
