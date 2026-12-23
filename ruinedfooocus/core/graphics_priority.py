"""Other programs go first on the graphics card (Windows).

Windows ranks programs on the card. With equal rank a picture being made takes the card
from a game or a video for as long as its operations last; one rank lower, RF works in the
time the others leave, and as fast as before when they leave all of it. Lowering the own
rank needs no special rights.
"""

import sys

IDLE, BELOW_NORMAL, NORMAL = 0, 1, 2
# RF_GPU_PRIORITY=normal shares the card equally, idle takes only what nobody wants.
CHOICES = {"normal": NORMAL, "below": BELOW_NORMAL, "idle": IDLE}


def wanted():
    """RF's rank on the card."""
    import os

    return CHOICES.get(os.environ.get("RF_GPU_PRIORITY", "").strip().lower(), BELOW_NORMAL)


def set_class(value, handle=None):
    """Give a process (this one by default) a rank on the card; whether Windows took it."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    try:
        if handle is None:
            kernel = ctypes.WinDLL("kernel32")
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            handle = kernel.GetCurrentProcess()
        call = ctypes.WinDLL("gdi32").D3DKMTSetProcessSchedulingPriorityClass
        call.argtypes = [wintypes.HANDLE, ctypes.c_int]
        return call(int(handle), int(value)) == 0
    except (OSError, AttributeError, TypeError, ValueError):  # Not on this Windows.
        return False


def get_class():
    """This process's rank on the card, or None when Windows doesn't say."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    try:
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        call = ctypes.WinDLL("gdi32").D3DKMTGetProcessSchedulingPriorityClass
        call.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_int)]
        value = ctypes.c_int(-1)
        return value.value if call(kernel.GetCurrentProcess(), ctypes.byref(value)) == 0 else None
    except (OSError, AttributeError):
        return None


_lowered: set[int] = set()


def _engine(pid):
    """Lower an engine RF started; False until it has opened the card (Windows refuses
    the rank before that)."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x0200 | 0x1000, False, int(pid))  # Set and query only.
    if not handle:
        return False
    try:
        return set_class(wanted(), handle)
    finally:
        kernel.CloseHandle(handle)


def yield_to_others(engines=()):
    """One rank below other programs for this process and the ``engines`` (pids) it started.
    Called again and again: each is lowered once, as soon as Windows takes it."""
    if sys.platform != "win32":
        return False
    import os

    engines = set(engines) - {os.getpid()}
    _lowered.intersection_update(engines | {os.getpid()})
    if os.getpid() not in _lowered and set_class(wanted()):
        _lowered.add(os.getpid())
    for pid in engines - _lowered:
        if _engine(pid):
            _lowered.add(pid)
    return os.getpid() in _lowered
