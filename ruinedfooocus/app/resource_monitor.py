"""RAM and VRAM: what RF and other programs hold, and freeing RF's models when idle.

A background thread samples every few seconds:

* RAM: the system's total and available memory, and the resident memory of RF's
  process tree (the backend, llama-server, audio.cpp's server).
* VRAM (Windows, through the same per-process GPU counters `vram_budget` uses):
  dedicated memory of each RF process on the busiest adapter, what every other
  program holds there, and the adapter's size (from PyTorch once it is loaded).

While no job is queued or running it frees RF's models (`release_all`):

* when other programs need the GPU or RAM (a game starts): free VRAM below
  ``max(1 GiB, 6 %)`` of the card, or available RAM below 1.5 GiB, while RF holds
  more than 1 GiB of it;
* after ``unload_idle_minutes`` without work (Settings; 0 turns it off).

Freeing is announced on the WebSocket (``system.memory_released``) and listed in
``GET /api/v1/system/resources``.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time

from ruinedfooocus.app import game_watch
from ruinedfooocus.core import graphics_priority

GIB = 1024**3
INTERVAL = 5.0
# Beside a game RF lets go of its models this soon after the last job.
GAME_IDLE_SECONDS = 60.0
DEFAULT_IDLE_MINUTES = 15
# others_floor: the least VRAM other programs used while RF held its models.
_state = {"last": None, "idle_since": None, "released": None, "thread": None, "others_floor": None}
_lock = threading.Lock()


def _rf_processes():
    """{pid: role} for RF's backend and its child processes (llama-server,
    audio.cpp's server, helpers), which all run as RF's children."""
    roles = {os.getpid(): "app"}
    try:
        import psutil

        for child in psutil.Process().children(recursive=True):
            roles.setdefault(child.pid, _role_of(child))
    except Exception:  # psutil missing or a child already gone.
        pass
    return roles


def _role_of(process):
    try:
        name = process.name().lower()
    except Exception:
        return "other"
    if "llama" in name:
        return "chat"
    if "audiocpp" in name:
        return "audio"
    return "helper"


def _ram(roles):
    try:
        import psutil
    except ImportError:
        return None
    memory = psutil.virtual_memory()
    by_role: dict[str, int] = {}
    for pid, role in roles.items():
        try:
            rss = psutil.Process(pid).memory_info().rss
        except Exception:
            continue
        by_role[role] = by_role.get(role, 0) + rss
    return {
        "total": memory.total,
        "available": memory.available,
        "rf": sum(by_role.values()),
        "rf_by_role": by_role,
    }


def _process_vram(pids):
    """{pid: VRAM bytes} on Linux: nvidia-smi, else the kernel's per-process counters
    (AMD's KFD for ROCm, the DRM file info of amdgpu, xe and i915 for Vulkan)."""
    import re
    import shutil
    import subprocess
    from pathlib import Path

    used = {}
    if shutil.which("nvidia-smi"):
        query = ["nvidia-smi", "--query-compute-apps=pid,used_memory"]
        try:
            rows = subprocess.run(
                [*query, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5
            ).stdout
        except (OSError, subprocess.SubprocessError):
            rows = ""
        for pid, mib in re.findall(r"^\s*(\d+)\s*,\s*(\d+)", rows, re.M):
            used[int(pid)] = used.get(int(pid), 0) + int(mib) * 1024**2
    for pid in pids:
        if pid in used:
            continue
        clients = {}
        try:
            for info in Path(f"/proc/{pid}/fdinfo").iterdir():
                text = info.read_text(errors="ignore")
                client = re.search(r"^drm-client-id:\s*(\d+)", text, re.M)
                sizes = re.findall(
                    r"^drm-(?:memory|resident)-vram\d*:\s*(\d+)\s*(KiB|MiB)?", text, re.M
                )
                if client and sizes:
                    clients[client.group(1)] = max(
                        int(n) * {"KiB": 1024, "MiB": 1024**2}.get(unit, 1) for n, unit in sizes
                    )
        except OSError:
            pass
        rocm = 0
        for file in Path(f"/sys/class/kfd/kfd/proc/{pid}").glob("vram_*"):
            try:
                rocm += int(file.read_text())
            except (OSError, ValueError):
                pass
        if clients or rocm:
            used[pid] = max(sum(clients.values()), rocm)
    return used


def _own_vram(torch) -> int:
    """What this process holds on the card, by its own count: under WSL the driver tells
    nobody which process uses the memory, and RF's own models passed for another program's."""
    held = 0
    try:
        held += int(torch.cuda.memory_reserved())
    except Exception:
        pass
    aimdo = sys.modules.get("comfy_aimdo.control")  # ComfyUI's DynamicVRAM weights.
    try:
        held += int(aimdo.get_total_vram_usage()) if aimdo is not None else 0
    except Exception:
        pass
    return held


def _device_vram(roles):
    """The GPU's memory where Windows' counters do not exist: the driver's own free and
    total (CUDA, ROCm, Intel XPU)."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
        elif torch is not None and getattr(torch, "xpu", None) and torch.xpu.is_available():
            free, total = torch.xpu.mem_get_info()
        else:
            return None
        used = _process_vram(roles)
        if os.getpid() in roles and not used.get(os.getpid()):
            used = {**used, os.getpid(): min(_own_vram(torch), int(total) - int(free))}
    except Exception:
        return None
    by_role = {}
    for pid, role in roles.items():
        if used.get(pid):
            by_role[role] = by_role.get(role, 0) + used[pid]
    rf = sum(by_role.values())
    return {
        "total": int(total),
        "rf": rf,
        "rf_by_role": by_role,
        "others": max(0, int(total) - int(free) - rf),
        "free": int(free),
        "shared": False,
    }


def _vram(roles):
    from ruinedfooocus.backends.comfy import vram_budget

    if sys.platform != "win32":
        measured = _device_vram(roles)
        if measured is not None:
            return measured

    try:
        items = vram_budget._counter_items()
    except Exception:
        items = None
    try:
        adapters = vram_budget.adapter_memory()
    except Exception:
        adapters = {}
    total = None
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            total = int(torch.cuda.mem_get_info()[1])
    except Exception:
        total = None
    empty = {"total": total, "rf": None, "rf_by_role": {}, "others": None, "free": None}
    if not items:
        return empty
    # An integrated GPU (Intel Iris Xe and similar) works in shared system memory,
    # where its dedicated counters stay near zero: count its shared usage too.
    integrated = {luid for luid, facts in adapters.items() if facts.get("integrated")}
    if integrated:
        try:
            items = list(items) + [
                (name, value)
                for name, value in vram_budget._counter_items(vram_budget.SHARED_COUNTER) or ()
                if (match := vram_budget._INSTANCE.search(name or ""))
                and match.group(2).lower() in integrated
            ]
        except Exception:
            pass
    by_adapter: dict[str, int] = {}
    per_pid: dict[tuple[str, int], int] = {}
    for name, value in items:
        match = vram_budget._INSTANCE.search(name or "")
        if not match:
            continue
        pid, adapter = int(match.group(1)), match.group(2).lower()
        by_adapter[adapter] = by_adapter.get(adapter, 0) + value
        per_pid[(adapter, pid)] = per_pid.get((adapter, pid), 0) + value
    if not by_adapter:
        return empty
    busiest = max(by_adapter, key=by_adapter.get)
    facts = adapters.get(busiest) or {}
    if total is None or facts.get("integrated"):
        total = facts.get("total") or total
    by_role: dict[str, int] = {}
    others = 0
    for (adapter, pid), value in per_pid.items():
        if adapter != busiest:
            continue
        role = roles.get(pid)
        if role is None:
            others += value
        else:
            by_role[role] = by_role.get(role, 0) + value
    rf = sum(by_role.values())
    free = None if total is None else max(0, total - rf - others)
    return {
        "total": total,
        "rf": rf,
        "rf_by_role": by_role,
        "others": others,
        "free": free,
        "shared": bool(facts.get("integrated")),
    }


def _busy() -> bool:
    lifecycle = sys.modules.get("ruinedfooocus.app.resource_lifecycle")
    registry = getattr(lifecycle, "registry", None)
    if registry is None:
        return False
    with registry.condition:
        return any(not item.finished for item in registry.jobs.values())


def _computing() -> bool:
    lifecycle = sys.modules.get("ruinedfooocus.app.resource_lifecycle")
    registry = getattr(lifecycle, "registry", None)
    return registry is not None and registry.computing()


def sample(roles=None) -> dict:
    roles = _rf_processes() if roles is None else roles
    return {
        "time": time.time(),
        "ram": _ram(roles),
        "vram": _vram(roles),
        "busy": _computing(),
        "game": game_watch.running(),
    }


def idle_minutes_setting() -> float:
    state = sys.modules.get("ruinedfooocus.app.state")
    settings = getattr(getattr(state, "settings", None), "default_settings", {}) or {}
    value = settings.get("unload_idle_minutes", DEFAULT_IDLE_MINUTES)
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return float(DEFAULT_IDLE_MINUTES)


def release_reason(
    snapshot: dict, idle_seconds: float, idle_minutes: float, others_floor: int | None = None
) -> str | None:
    """Why RF should free its models now, or None. Pure, for tests.

    Low free VRAM alone is no reason: llama.cpp fits a large model to leave about
    1-2 GiB free. Other programs must also have grown by a GiB or more since RF
    loaded its models (``others_floor``, the least they used meanwhile)."""
    if snapshot.get("busy"):
        return None
    vram, ram = snapshot.get("vram") or {}, snapshot.get("ram") or {}
    rf_vram = vram.get("rf") or 0
    total, free = vram.get("total"), vram.get("free")
    others = vram.get("others") or 0
    grew = others_floor is None or others - others_floor >= GIB
    if total and free is not None and rf_vram > GIB and free < max(GIB, total * 0.06) and grew:
        return "Other programs need GPU memory"
    if ram and ram.get("available", GIB * 64) < 1.5 * GIB and (ram.get("rf") or 0) > 2 * GIB:
        return "The system is low on RAM"
    if snapshot.get("game") and rf_vram > GIB and idle_seconds >= GAME_IDLE_SECONDS:
        return f"{snapshot['game']} is running"
    holds = rf_vram > GIB or (ram.get("rf") or 0) > 6 * GIB
    if idle_minutes > 0 and idle_seconds >= idle_minutes * 60 and holds:
        return f"Idle for {int(idle_minutes)} minutes"
    return None


def _release(reason: str, snapshot: dict) -> None:
    from ruinedfooocus.app.resource_lifecycle import ComputeBusy, release_all

    try:
        released = release_all()
    except ComputeBusy:
        return
    if not released:
        return
    record = {
        "time": time.time(),
        "reason": reason,
        "unloaded": released,
        "vram_before": (snapshot.get("vram") or {}).get("rf"),
    }
    with _lock:
        _state["released"] = record
    print(f"[Memory] {reason}: freed {', '.join(released)}.", flush=True)
    try:
        from ruinedfooocus.server.ws import ws_manager

        ws_manager.broadcast_sync("system.memory_released", record)
    except Exception:
        pass


def _loop(stop: threading.Event) -> None:
    pause = 0.0  # At once first: starting is the busiest time on the processor.
    while not stop.wait(pause):
        pause = INTERVAL
        try:
            own = _rf_processes()
            graphics_priority.yield_to_others(own)
            game_watch.calm_processor(own, game_watch.update(own), _busy())
            snapshot = sample(own)
            now = snapshot["time"]
            with _lock:
                if snapshot["busy"]:
                    _state["idle_since"] = None
                elif _state["idle_since"] is None:
                    _state["idle_since"] = now
                idle_seconds = now - (_state["idle_since"] or now)
                _state["last"] = snapshot
                vram = snapshot.get("vram") or {}
                if (vram.get("rf") or 0) > GIB and vram.get("others") is not None:
                    floor = _state["others_floor"]
                    _state["others_floor"] = (
                        vram["others"] if floor is None else min(floor, vram["others"])
                    )
                else:
                    _state["others_floor"] = None  # RF holds nothing: start afresh.
                others_floor = _state["others_floor"]
            reason = release_reason(snapshot, idle_seconds, idle_minutes_setting(), others_floor)
            if reason:
                _release(reason, snapshot)
                with _lock:
                    _state["idle_since"] = time.time()
                    _state["others_floor"] = None
        except Exception as error:  # The monitor never takes the app down.
            logging.debug("[Memory] sample failed: %s", error)


def start() -> threading.Event:
    """Start the monitor once; returns its stop event."""
    with _lock:
        if _state["thread"] is not None:
            return _state["thread"]
        stop = threading.Event()
        threading.Thread(
            target=_loop, args=(stop,), name="rf-resource-monitor", daemon=True
        ).start()
        _state["thread"] = stop
        return stop


def status() -> dict:
    """The latest sample (taking one when none exists yet) and the release policy."""
    with _lock:
        last = _state["last"]
        idle_since = _state["idle_since"]
        released = _state["released"]
    if last is None:
        last = sample()
    now = time.time()
    from ruinedfooocus.backends.comfy.pacing import wanted_share

    return {
        **last,
        "game_share": wanted_share(),
        "idle_seconds": None if idle_since is None else round(now - idle_since),
        "unload_idle_minutes": idle_minutes_setting(),
        "last_release": released,
    }
