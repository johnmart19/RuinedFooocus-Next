"""The report on Settings > Hardware & Runtime > Updates and tools: what RF runs on and
what is wrong, as plain facts for the page and for a support request.

It holds names, sizes and versions only: no folders, keys, user or computer names.
"""

import os
import platform
import re
import runpy
from pathlib import Path

GB = 1024**3
LOW_DISK = 15 * GB
_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


def processor_name() -> str:
    try:
        if os.name == "nt":
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                name = winreg.QueryValueEx(handle, "ProcessorNameString")[0]
        else:
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            name = re.search(r"model name\s*:\s*(.+)", text)[1]
        return " ".join(str(name).split())
    except (OSError, TypeError):
        return platform.machine()


def _windows_cards() -> list[dict]:
    """Name, memory and driver of each display adapter, from the registry."""
    import winreg

    cards = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS) as root:
        for index in range(winreg.QueryInfoKey(root)[0]):
            name = winreg.EnumKey(root, index)
            if not name.isdigit():
                continue
            try:
                with winreg.OpenKey(root, name) as handle:

                    def value(field, handle=handle):
                        try:
                            return winreg.QueryValueEx(handle, field)[0]
                        except OSError:
                            return None

                    device = re.search(
                        r"ven_([0-9a-f]{4})&dev_([0-9a-f]{4})",
                        str(value("MatchingDeviceId")).lower(),
                    )
                    memory = value("HardwareInformation.qwMemorySize")
                    release = value("RadeonSoftwareVersion")
                    driver = value("DriverVersion")
                    if device and device[1] == "10de" and driver:
                        # 32.0.15.8142 is NVIDIA's 581.42.
                        digits = str(driver).replace(".", "")[-5:]
                        release = f"{digits[:3]}.{digits[3:]}"
                    if device:
                        cards.append(
                            dict(
                                pci_id=f"{device[1]}:{device[2]}",
                                name=value("DriverDesc"),
                                memory=memory if isinstance(memory, int) else None,
                                driver=f"{release} ({driver})" if release else driver,
                            )
                        )
            except OSError:  # A leftover entry that can't be read.
                continue
    return cards


def _linux_cards() -> list[dict]:
    """Memory and driver of each card, from the kernel."""
    cards = []

    def read(path):
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        device = card / "device"
        vendor, product = read(device / "vendor")[2:], read(device / "device")[2:]
        if "-" in card.name or not vendor or not product:
            continue
        memory = read(device / "mem_info_vram_total")
        try:
            module = (device / "driver").resolve(strict=True).name
        except OSError:
            module = ""
        version = read(Path("/sys/module") / module / "version") if module else ""
        cards.append(
            dict(
                pci_id=f"{vendor}:{product}",
                name=None,
                memory=int(memory) if memory.isdigit() else None,
                driver=f"{module} {version}".strip() or None,
            )
        )
    return cards


def _cards(adapters, vram) -> list[dict]:
    """The detected cards, with the memory and driver the system knows of each."""
    try:
        known = _windows_cards() if os.name == "nt" else _linux_cards()
    except (OSError, ImportError):
        known = []
    rows = []
    for adapter in adapters:
        match = next((card for card in known if card["pci_id"] == adapter.get("pci_id")), None)
        if match:
            known.remove(match)  # Two equal cards are two entries.
        facts = match or {}
        total = facts.get("memory")
        integrated = bool(adapter.get("integrated"))
        if not total and len(adapters) == 1:
            total = (vram or {}).get("total")
        rows.append(
            dict(
                name=facts.get("name") or adapter.get("name") or "GPU",
                memory=total or None,
                driver=facts.get("driver"),
                integrated=integrated,
            )
        )
    return rows


def _comfyui_version() -> str | None:
    from ruinedfooocus.core.paths import APP_ROOT

    try:
        path = APP_ROOT / "repositories" / "ComfyUI" / "comfyui_version.py"
        return str(runpy.run_path(str(path))["__version__"])
    except Exception:  # Not installed yet, or a broken checkout.
        return None


def _llama_builds() -> list[str]:
    """ "b13701 (Vulkan)" for each installed llama.cpp."""
    from ruinedfooocus.backends.llama.llama_runtime_info import _build_label, _installed_binaries

    kinds = (
        ("vulkan", "Vulkan"),
        ("cuda", "CUDA"),
        ("rocm", "ROCm"),
        ("hip", "ROCm"),
        ("sycl", "SYCL"),
        ("openvino", "OpenVINO"),
        ("cpu", "CPU"),
    )
    rows = []
    for binary in _installed_binaries()[0]:
        build, _, rest = _build_label(binary).partition(" / ")
        kind = next((label for word, label in kinds if word in rest.lower()), "")
        rows.append(f"{build} ({kind})" if kind else build)
    return list(dict.fromkeys(rows))


def _audio_cpp() -> str | None:
    from ruinedfooocus.backends.audiocpp.runtime import installed

    build = installed()
    if not build:
        return None
    kind = {"cuda": "CUDA", "vulkan": "Vulkan", "rocm": "ROCm", "cpu": "CPU"}.get(
        str(build.get("backend")).lower(), ""
    )
    return f"{build.get('tag', '')} ({kind})".strip() if kind else str(build.get("tag") or "")


def _quiet(call, *args):
    try:
        return call(*args)
    except Exception:  # One fact that can't be read must not hide the others.
        return None


def problems(facts, payload, *, automatic_cpu=False) -> list[dict]:
    """What is wrong and what to do about it, in fixed English sentences."""
    found = []

    def add(text, action):
        found.append(dict(text=text, action=action))

    supported = {
        row["id"]
        for row in payload.get("image_backends") or ()
        if row.get("supported") and row.get("id") in ("rocm", "cuda", "xpu")
    }
    wants_cpu = payload.get("cpu_everywhere") or any(
        row.get("id") == "cpu" and row.get("selected")
        for row in payload.get("image_backends") or ()
    )
    kind = (facts.get("torch") or {}).get("kind")
    if (payload.get("gpus") or {}).get("state") == "unknown":
        add(
            "RF could not read the list of graphics cards.",
            "Restart the PC. If it stays, install the newest graphics driver.",
        )
    elif not facts["gpus"]:
        add(
            "No graphics card was found, so pictures are made on the processor. That is slow.",
            "If this PC has a graphics card, install its newest driver and restart the PC.",
        )
    if not (facts.get("torch") or {}).get("version"):
        add(
            "PyTorch is not installed. Pictures need it.",
            "Start RF once with an internet connection: it installs PyTorch by itself.",
        )
    elif supported and kind == "cpu" and not wants_cpu:
        add(
            "The installed PyTorch can't use the graphics card.",
            "Open Maintenance, press Reinstall PyTorch on next online launch and restart RF.",
        )
    elif automatic_cpu and supported and not wants_cpu:
        add(
            "Pictures run on the processor now, because PyTorch could not start the graphics card.",
            "Install the newest graphics driver and restart the PC.",
        )
    if not facts.get("comfyui"):
        add(
            "ComfyUI is missing. Pictures, video and 3D need it.",
            "Start RF once with an internet connection: it downloads ComfyUI by itself.",
        )
    if (facts.get("update") or {}).get("ok") is False:
        add(
            "The last update of ComfyUI or llama.cpp failed a check and was undone.",
            "Nothing to do: RF goes on with the version that worked.",
        )
    free = facts.get("disk_free")
    if free is not None and free < LOW_DISK:
        add(
            "The drive with RF is almost full.",
            "Free some space: open Maintenance, or remove models you no longer use.",
        )
    return found


def build(payload, *, app_version=None, automatic_cpu=False) -> dict:
    """The report for a /hardware payload."""
    import shutil

    from ruinedfooocus.core.paths import data_path

    system = str(payload.get("os_label") or platform.system())
    if platform.system() == "Windows":
        system = f"Windows {platform.release()} ({platform.version().rpartition('.')[2]})"
    memory = cores = threads = None
    try:
        import psutil

        memory = psutil.virtual_memory()
        cores, threads = psutil.cpu_count(logical=False), psutil.cpu_count()
    except (ImportError, OSError):
        threads = os.cpu_count()
    sources = payload.get("native_sources") or {}
    result = sources.get("last_result")
    facts = dict(
        app=app_version,
        system=system,
        processor=_quiet(processor_name),
        cores=cores,
        threads=threads,
        memory_total=memory.total if memory else None,
        memory_free=memory.available if memory else None,
        disk_free=getattr(_quiet(shutil.disk_usage, data_path()), "free", None),
        gpus=_quiet(_cards, payload.get("adapters") or [], payload.get("vram")) or [],
        torch=dict(
            version=(payload.get("runtimes") or {}).get("torch"),
            kind=(payload.get("runtimes") or {}).get("kind"),
        ),
        running=payload.get("torch_platform"),
        comfyui=_quiet(_comfyui_version),
        llama=_quiet(_llama_builds) or [],
        audio_cpp=_quiet(_audio_cpp),
        update=dict(
            checked_at=sources.get("checked_at"),
            ok=None if not result else result == "ok",
        ),
    )
    facts["problems"] = problems(facts, payload, automatic_cpu=automatic_cpu)
    return facts
