"""Whether a game runs beside RF (Windows): it gets more room on the graphics card.

A game is a program that fills the screen and holds a good part of the card itself. A
browser showing a full-screen video is none: its graphics memory belongs to a helper. Once
seen it counts until it lets go of the card, also while the user has switched away.
"""

import os
import sys

GIB = 1024**3
WATCHES = sys.platform == "win32"
HOLDS = 1.0 * GIB
DESKTOP = frozenset(("explorer.exe", "dwm.exe", "chrome.exe", "msedge.exe", "firefox.exe"))
_game: dict = {"pid": None, "name": None}


def _front_window():
    """(pid, name) of the program whose window fills its screen in front, or None."""
    import ctypes
    from ctypes import wintypes

    user = ctypes.WinDLL("user32")
    user.GetForegroundWindow.restype = wintypes.HWND
    user.MonitorFromWindow.restype = wintypes.HANDLE
    user.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    window = user.GetForegroundWindow()
    if not window:
        return None

    class MonitorInfo(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD),
            ("whole", wintypes.RECT),
            ("work", wintypes.RECT),
            ("flags", wintypes.DWORD),
        ]

    info, box = MonitorInfo(size=ctypes.sizeof(MonitorInfo)), wintypes.RECT()
    user.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
    user.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    if not user.GetMonitorInfoW(user.MonitorFromWindow(window, 2), ctypes.byref(info)):
        return None
    if not user.GetWindowRect(window, ctypes.byref(box)):
        return None
    screen = info.whole
    if (
        box.left > screen.left
        or box.top > screen.top
        or box.right < screen.right
        or box.bottom < screen.bottom
    ):
        return None
    pid = wintypes.DWORD()
    user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user.GetWindowThreadProcessId(window, ctypes.byref(pid))
    try:
        import psutil

        return pid.value, psutil.Process(pid.value).name()
    except Exception:
        return pid.value, ""


def decide(front, held, own, before=None):
    """(pid, name) of the running game, or None. ``held``: the card memory per pid;
    ``own``: RF's pids; ``before``: the game seen last time. Pure, for tests."""
    if before and before[0] is not None and held.get(before[0], 0) >= HOLDS:
        return before
    if front is None:
        return None
    pid, name = front
    if pid in own or name.lower() in DESKTOP or held.get(pid, 0) < HOLDS:
        return None
    return front


def update(own=()):
    """Look again; the game's name, or None. Called by the resource monitor."""
    if sys.platform != "win32":
        return None
    from ruinedfooocus.backends.comfy import vram_budget

    held: dict[int, int] = {}
    for name, value in vram_budget._counter_items() or ():
        if match := vram_budget._INSTANCE.search(name or ""):
            pid = int(match.group(1))
            held[pid] = held.get(pid, 0) + value
    found = decide(_front_window(), held, {os.getpid(), *own}, (_game["pid"], _game["name"]))
    if found and found[0] != _game["pid"]:
        print(f"[Memory] {found[1] or 'A game'} is running: RF leaves it more room.", flush=True)
    elif not found and _game["pid"] is not None:
        print("[Memory] The game let go of the graphics card.", flush=True)
    _game["pid"], _game["name"] = found or (None, None)
    return _game["name"] if found else None


def running():
    """The game seen last, or None."""
    return _game["name"] if _game["pid"] is not None else None


def room(total):
    """Bytes to leave free for the game to grow into: 2 GB of 24, 0.7 GB of 8."""
    return int((total or 0) / 12) if _game["pid"] is not None else 0


_calmed: dict[int, int] = {}
_threads: dict = {"all": None}


def _draws_on_processor():
    management = sys.modules.get("comfy.model_management")
    try:
        return management is not None and management.get_torch_device().type == "cpu"
    except Exception:
        return False


def own_threads(count):
    """The processor threads RF keeps to beside a game: the last quarter, two at least."""
    return list(range(count))[-max(2, count // 4) :]


def calm_processor(pids, game, busy=False):
    """Keep RF and its engines out of the game's way on the processor, and undo it after
    the game. A precaution: some games use nearly every thread. It costs RF nothing: a
    picture took 11.3 s with and without it, also on a fully loaded processor (24 December
    2026). What it gives the game is not measured. ``busy``: RF has a job."""
    if sys.platform != "win32":
        return
    import psutil

    me = os.getpid()
    if game and _threads["all"] is None:
        _threads["all"] = psutil.Process(me).cpu_affinity()
    for pid in {me, *pids} if game else list(_calmed):
        try:
            process = psutil.Process(pid)
            if not game:
                process.nice(_calmed.pop(pid))
                process.cpu_affinity(_threads["all"])
                continue
            if pid not in _calmed:
                before = process.nice()
                process.cpu_affinity(own_threads(len(_threads["all"])))
                _calmed[pid] = before
            # While the card draws, RF hands it each piece of work: that must not wait.
            hands_over = pid == me and busy and not _draws_on_processor()
            rank = _calmed[pid] if hands_over else psutil.BELOW_NORMAL_PRIORITY_CLASS
            if process.nice() != rank and _calmed[pid] == psutil.NORMAL_PRIORITY_CLASS:
                process.nice(rank)
        except (psutil.Error, OSError, ValueError):  # It ended meanwhile.
            _calmed.pop(pid, None)
