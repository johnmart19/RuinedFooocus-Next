"""Detected hardware and the backend choices valid for it.

Nothing here initialises CUDA/HIP, loads a model or imports PyTorch: GPUs come
from a PCI scan (``torchruntime.device_db``), and installed runtimes are read from package metadata
and the llama.cpp cache directory.
"""

import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess

from ruinedfooocus.core.settings_schema import XLLAMACPP_BACKENDS

VENDORS = {"10de": "nvidia", "1002": "amd", "8086": "intel"}
VENDOR_LABELS = {"nvidia": "NVIDIA", "amd": "AMD", "intel": "Intel", "other": "Other"}

_gpus = None
_gpu_scan_state = "unknown"
# Windows host query used from WSL, where lspci shows only the virtual adapter.
_HOST_QUERY = (
    "Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID | ConvertTo-Json"
)
_WINDOWS_POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"


def _vendor(vendor_id):
    return VENDORS.get(str(vendor_id or "").lower(), "other")


def _windows_gpu_names():
    """{(vendor, device): adapter name} from ``Win32_VideoController``; {} if unavailable."""
    executable = shutil.which("powershell") or shutil.which("powershell.exe")
    if not executable:
        return {}
    try:
        result = subprocess.run(
            [executable, "-NoProfile", "-NonInteractive", "-Command", _HOST_QUERY],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    names = {}
    for gpu in parse_host_gpus(result.stdout) if result.returncode == 0 else []:
        names[tuple(gpu["pci_id"].split(":"))] = gpu["name"]
    return names


def _linux_gpu_names(output):
    """{(vendor, device): name} from ``lspci -nn`` text."""
    names = {}
    for line in (output or "").splitlines():
        match = re.search(r"\]:\s*(.+?)\s*\[([0-9a-f]{4}):([0-9a-f]{4})\]", line, re.I)
        if match:
            names[(match[2].lower(), match[3].lower())] = match[1]
    return names


def scan_gpus(device_db=None):
    """torchruntime's PCI scan, keeping GPUs its device database does not list.

    The database lags new hardware (for example many Meteor Lake, Arrow Lake,
    Lunar Lake, Panther Lake and Battlemage IDs), and ``get_gpus`` silently drops
    unknown IDs. Those come back with the operating system's adapter name, an
    Intel code name where the ID identifies one, and integrated/discrete from
    ``integrated_gpu``. Returns ``torchruntime.device_db.GPU`` objects.
    """
    from ruinedfooocus.packaging import integrated_gpu

    if device_db is None:
        from torchruntime import device_db
    if not hasattr(device_db, "get_pci_ids"):
        return device_db.get_gpus()
    pci_ids = device_db.get_pci_ids()
    known = list(device_db.get_device_infos(pci_ids))
    named = {(gpu.vendor_id.lower(), gpu.device_id.lower()) for gpu in known}
    missing = [
        (vendor.lower(), device.lower())
        for vendor, device in dict.fromkeys(pci_ids)
        if vendor.lower() in VENDORS and (vendor.lower(), device.lower()) not in named
    ]
    if not missing:
        return known
    system = platform.system()
    if system == "Windows":
        names = _windows_gpu_names()
    elif system == "Linux":
        names = _linux_gpu_names(device_db.get_linux_output())
    else:
        names = {}
    for vendor, device in missing:
        name = names.get((vendor, device)) or f"{VENDOR_LABELS[VENDORS[vendor]]} GPU"
        family = integrated_gpu.intel_family(device) if vendor == integrated_gpu.INTEL else None
        if family and family.lower() not in name.lower():
            name = f"{family} [{name}]"
        gpu = {"vendor": VENDORS[vendor], "pci_id": f"{vendor}:{device}", "name": name}
        known.append(
            device_db.GPU(
                vendor,
                VENDOR_LABELS[VENDORS[vendor]],
                device,
                name,
                integrated_gpu.is_integrated(gpu) is not True,
            )
        )
    return known


def is_wsl(system=None, release=None):
    system = system or platform.system()
    release = (release if release is not None else platform.release()).lower()
    return system == "Linux" and ("microsoft" in release or "wsl" in release)


def identify_adapters(gpus, *, location="native", source="pci"):
    """Preserve duplicate cards and keep inventory IDs distinct from runtime IDs.

    A PCI product ID is not a physical identity. Ordinal fallback IDs explicitly
    have ``identity_stable=False`` and must be rebound at runtime verification.
    """
    from ruinedfooocus.packaging.integrated_gpu import is_integrated

    found, occurrences = [], {}
    for item in gpus:
        gpu = dict(item)
        gpu.setdefault("integrated", is_integrated(gpu))
        gpu.setdefault("location", location)
        gpu.setdefault("source", source)
        gpu.setdefault("kind", "gpu")
        key = (gpu["location"], gpu.get("pci_id", "unknown"))
        ordinal = occurrences.get(key, 0)
        occurrences[key] = ordinal + 1
        hardware_id = gpu.get("hardware_id")
        gpu.setdefault(
            "adapter_id", f"{gpu['location']}:{hardware_id or key[1] + ':' + str(ordinal)}"
        )
        gpu.setdefault("identity_stable", bool(hardware_id))
        if gpu["location"] == "host":
            gpu.setdefault("guest_available", None)
        found.append(gpu)
    return found


def parse_host_gpus(text):
    """Parse ``Win32_VideoController`` JSON; virtual and basic display adapters are skipped."""
    try:
        rows = json.loads(text or "[]")
    except ValueError:
        return []
    rows = [rows] if isinstance(rows, dict) else rows if isinstance(rows, list) else []
    found = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        match = re.search(
            r"VEN_([0-9a-f]{4})&DEV_([0-9a-f]{4})", str(row.get("PNPDeviceID") or ""), re.I
        )
        if not match or match[1].lower() not in VENDORS:
            continue
        found.append(
            {
                "vendor": _vendor(match[1]),
                "name": str(row.get("Name") or "GPU"),
                "pci_id": f"{match[1]}:{match[2]}".lower(),
                "hardware_id": str(row.get("PNPDeviceID")),
            }
        )
    return identify_adapters(found, location="host", source="windows-host")


def wsl_host_gpus():
    """GPUs of the Windows host as seen from WSL, through Windows interop; [] if unavailable."""
    executable = shutil.which("powershell.exe") or (
        _WINDOWS_POWERSHELL if os.path.exists(_WINDOWS_POWERSHELL) else None
    )
    if not executable:
        return []
    try:
        result = subprocess.run(
            [executable, "-NoProfile", "-NonInteractive", "-Command", _HOST_QUERY],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse_host_gpus(result.stdout) if result.returncode == 0 else []


def detect_gpus(refresh=False):
    """Cached passive adapter inventory; never runs nvidia-smi or compute checks."""
    global _gpus, _gpu_scan_state
    if _gpus is not None and not refresh:
        return [dict(gpu) for gpu in _gpus]
    found = []
    try:
        for gpu in scan_gpus():
            hardware_id = getattr(gpu, "instance_id", None) or getattr(gpu, "pci_bus_id", None)
            found.append(
                {
                    "vendor": _vendor(gpu.vendor_id),
                    "name": str(gpu.device_name),
                    "pci_id": f"{gpu.vendor_id}:{gpu.device_id}".lower(),
                    **({"hardware_id": str(hardware_id)} if hardware_id else {}),
                }
            )
        _gpu_scan_state = "detected" if found else "absent"
    except Exception:
        # Detection is informational; an unreadable PCI list means "unknown".
        _gpu_scan_state = "unknown"
    found = identify_adapters(found, location="guest" if is_wsl() else "native")
    if is_wsl():
        # WSL shows only the Microsoft virtual adapter; the host lists the real GPUs.
        found = [gpu for gpu in found if not gpu["pci_id"].startswith("1414:")]
        # A host card is useful information, not proof of guest availability.
        # Do not deduplicate product IDs: identical adapters remain independent.
        found += identify_adapters(wsl_host_gpus(), location="host", source="windows-host")
        if found:
            _gpu_scan_state = "partial" if _gpu_scan_state == "unknown" else "detected"
    _gpus = found
    return [dict(gpu) for gpu in found]


def gpu_inventory(refresh=False):
    """Keep an unreadable scan distinct from an empty, successful inventory."""
    adapters = detect_gpus(refresh)
    return {"state": _gpu_scan_state, "adapters": adapters}


def has_vendor(gpus, vendor):
    return any(gpu.get("vendor") == vendor for gpu in gpus)


def installed_torch_kind(version=None):
    """Classify the installed torch build from its version string: cuda, rocm, cpu or None."""
    if version is None:
        try:
            version = importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            return None
    version = version.lower()
    if "+rocm" in version:
        return "rocm"
    if "+cu" in version:
        return "cuda"
    if "+xpu" in version:
        return "xpu"
    if "+cpu" in version:
        return "cpu"
    if "+" not in version:
        # Linux wheels from PyPI carry no local tag; the CUDA build depends on
        # NVIDIA's runtime packages, which identifies it without importing torch.
        try:
            installed = importlib.metadata.version("torch").lower()
            requirements = importlib.metadata.requires("torch") or []
        except importlib.metadata.PackageNotFoundError:
            return "other"
        if installed == version and any(
            requirement.lower().startswith("nvidia-") for requirement in requirements
        ):
            return "cuda"
    return "other"


def installed_runtimes(os_platform=None):
    """Cheap facts about the installed image runtime (no torch import)."""
    from ruinedfooocus.packaging.openvino_runtime import installed_version as openvino_version

    try:
        version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {"torch": version, "kind": installed_torch_kind(version), "openvino": openvino_version()}


def image_backend_choices(gpus, os_platform=None, installed=None, machine=None, *, decisions=None):
    """Installation catalogue; with decisions, only exact eligible routes.

    Without artifact decisions vendor matches are candidates, not usable devices.
    Saved unavailable choices must be retained by their profile/UI caller.
    """
    os_platform = os_platform or platform.system()
    machine = (machine or platform.machine()).lower()
    installed = installed or {}
    kind = installed.get("kind")
    supported_os = os_platform in ("Windows", "Linux")
    x64 = machine in ("amd64", "x86_64")
    choices = ["auto"]
    if decisions is not None:
        return choices + [
            name
            for name in ("cuda", "rocm", "xpu", "cpu")
            if any(
                row["operation"] == "image" and row["backend"] == name and row["eligible"]
                for row in decisions
            )
        ]
    if supported_os and (has_vendor(gpus, "nvidia") or kind == "cuda"):
        choices.append("cuda")
    # The exact GFX target is validated when the switch is applied; the UI never
    # calls the AMD installer helpers because they may install a detection package.
    if supported_os and ((has_vendor(gpus, "amd") and x64) or kind == "rocm"):
        choices.append("rocm")
    if supported_os and x64:
        from ruinedfooocus.packaging.vendor_admission import xpu_device_family_supported

        if any(
            gpu.get("vendor") == "intel" and xpu_device_family_supported(gpu.get("name", ""))
            for gpu in gpus
        ):
            choices.append("xpu")
        from ruinedfooocus.packaging.integrated_gpu import openvino_gpu_supported

        if any(openvino_gpu_supported(gpu) for gpu in gpus):
            choices.append("openvino")
    choices.append("cpu")
    return choices


def llm_backend_choices(gpus, system=None, machine=None, *, decisions=None):
    """llama.cpp backends from the installer, filtered to what this hardware can use."""
    if decisions is not None:
        return ["Auto"] + list(
            dict.fromkeys(
                row["backend"]
                for row in decisions
                if row["operation"] == "llama" and row["eligible"]
            )
        )
    from ruinedfooocus.backends.llama.llama_installer import backend_choices

    from ruinedfooocus.packaging.vendor_admission import xpu_device_family_supported

    choices = backend_choices(system, machine)
    nvidia, amd = has_vendor(gpus, "nvidia"), has_vendor(gpus, "amd")
    # SYCL uses the same oneAPI Level Zero runtime as PyTorch XPU: on an older
    # Iris Xe (Tiger Lake) both crash while listing devices, so only Arc and
    # Core Ultra GPUs get it.
    intel = any(
        gpu.get("vendor") == "intel" and xpu_device_family_supported(gpu.get("name", ""))
        for gpu in gpus
    )
    result = []
    for choice in choices:
        if choice in ("Auto", "CPU"):
            result.append(choice)
        elif choice == "Vulkan":
            if gpus:
                result.append(choice)
        elif choice == "ROCm":
            if amd:
                result.append(choice)
        elif choice == "SYCL":
            if intel:
                result.append(choice)
        elif "CUDA" in choice:
            # The local-build label is already filtered to a finished build.
            if nvidia:
                result.append(choice)
        else:
            result.append(choice)
    return result


# xllamacpp publishes one wheel index per backend; ROCm wheels are Linux x86_64-only.
XLLAMACPP_INDEXES = {
    "CPU": None,
    "Vulkan": "vulkan",
    "CUDA 12.8": "cu128",
    "CUDA 13.2": "cu132",
    "ROCm 6.4": "rocm-6.4.1",
    "ROCm 7.2": "rocm-7.2.4",
}


def rocm10_torch(version=None):
    """True when the installed PyTorch is a ROCm 10 build (from metadata, no import)."""
    if version is None:
        try:
            version = importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            return False
    return bool(re.search(r"\+rocm1\d", version))


def xllamacpp_backend_choices(
    gpus=(), system=None, machine=None, torch_version=None, *, decisions=None
):
    """xllamacpp wheel backends valid for this hardware (stable values).

    The newest xllamacpp ROCm wheel is built for ROCm 7.2. Loaded beside ROCm 10
    PyTorch in the same process it crashes, so it is offered only without ROCm 10
    PyTorch; native llama.cpp has the ROCm 10 build.
    """
    if decisions is not None:
        return ["Auto"] + list(
            dict.fromkeys(
                row["backend"]
                for row in decisions
                if row["operation"] == "xllamacpp" and row["eligible"]
            )
        )
    system = system or platform.system()
    arch = (machine or platform.machine()).lower()
    x64 = arch in ("amd64", "x86_64")
    arm64 = arch in ("arm64", "aarch64")
    allowed = {"Auto", "CPU"}
    # Vulkan wheels: Windows (x64, ARM64), Linux (x64), macOS (x64).
    vulkan_os = (
        (system == "Windows" and (x64 or arm64))
        or (system == "Linux" and x64)
        or (system == "Darwin" and x64)
    )
    if vulkan_os and gpus:
        allowed.add("Vulkan")
    # CUDA 12.8 / 13.2 wheels: Windows (x64) and Linux (x64, ARM64).
    cuda_os = (system == "Windows" and x64) or (system == "Linux" and (x64 or arm64))
    if cuda_os and has_vendor(gpus, "nvidia"):
        allowed.update(("CUDA 12.8", "CUDA 13.2"))
    # ROCm 6.4 / 7.2 wheels: Linux x64 only, incompatible in-process with ROCm 10 PyTorch.
    if system == "Linux" and x64 and has_vendor(gpus, "amd") and not rocm10_torch(torch_version):
        allowed.update(("ROCm 6.4", "ROCm 7.2"))
    return [choice for choice in XLLAMACPP_BACKENDS if choice in allowed]


def xllamacpp_installed():
    """``{"version", "backend"}`` of the installed xllamacpp wheel, or None.

    The backend comes from the index recorded at installation; an untracked install
    reports ``None`` as its backend.
    """
    try:
        version = importlib.metadata.version("xllamacpp")
    except importlib.metadata.PackageNotFoundError:
        return None
    backend = None
    try:
        from ruinedfooocus.core.native_runtime_paths import native_runtime_root

        marker = native_runtime_root("llama.cpp", "xllamacpp-backend.json")
        index = json.loads(marker.read_text(encoding="utf-8")).get("index", "")
        suffix = index.rstrip("/").rsplit("/", 1)[-1]
        backend = next(
            (name for name, value in XLLAMACPP_INDEXES.items() if value == suffix),
            "CPU" if "pypi.org" in index else None,
        )
    except (OSError, ValueError, AttributeError):
        pass
    return {"version": version, "backend": backend}


def llama_cached_servers(system=None, machine=None):
    """Mapping of backend name to cached ``llama-server`` path."""
    from ruinedfooocus.backends.llama import llama_installer as installer

    system = system or platform.system()
    machine = machine or platform.machine()
    executable = "llama-server.exe" if system == "Windows" else "llama-server"
    found = {}
    for backend in installer.backend_choices(system, machine):
        if backend in ("Auto",) or backend.startswith("CUDA (local"):
            continue
        try:
            _, _, directory = installer.runtime_package(system, machine, backend != "CPU", backend)
        except RuntimeError:
            continue
        if directory.is_dir():
            matches = list(directory.rglob(executable))
            if matches:
                found[backend] = str(matches[0].resolve())
    return found


def llama_installed(system=None, machine=None):
    """Backends whose official llama.cpp package already sits in the cache."""
    return list(llama_cached_servers(system, machine))


def component_status(os_platform=None):
    """Installed or active state per component, without loading models or probing devices."""
    os_platform = os_platform or platform.system()
    installed = installed_runtimes(os_platform)
    try:
        llama_paths = llama_cached_servers(os_platform)
    except Exception:
        llama_paths = {}
    return {
        "image": {
            "torch": installed["torch"],
            "kind": installed["kind"],
            "platform_override": os.environ.get("TORCH_PLATFORM") or None,
        },
        "llm": {
            "server_override": os.environ.get("LLAMA_SERVER") or None,
            "installed": list(llama_paths),
            "paths": llama_paths,
        },
    }
