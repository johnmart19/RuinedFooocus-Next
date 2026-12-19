"""What each component can use on this PC, and what is installed for it.

One row per component option: ComfyUI (PyTorch), llama.cpp and xllamacpp. Rows
are built from the GPU scan, the operating system (Windows, WSL or Linux) and installed package metadata or saved install records.
Nothing here imports PyTorch, loads a model or probes a device.
"""

from ruinedfooocus.packaging import hardware_inventory as inventory

COMPONENTS = ("ComfyUI (PyTorch)", "llama.cpp", "xllamacpp")

# Vendor each option needs; None means any machine (CPU) and "gpu" any GPU vendor.
IMAGE_VENDORS = {"cuda": "nvidia", "rocm": "amd", "xpu": "intel", "openvino": "intel", "cpu": None}
IMAGE_LABELS = {
    "cuda": "CUDA (NVIDIA)",
    "rocm": "ROCm (AMD)",
    "xpu": "XPU (Intel)",
    "openvino": "OpenVINO (Intel)",
    "cpu": "CPU",
}
LLAMA_VENDORS = {"CPU": None, "Vulkan": "gpu", "ROCm": "amd", "SYCL": "intel"}
XLLAMA_VENDORS = {
    "CPU": None,
    "Vulkan": "gpu",
    "CUDA 12.8": "nvidia",
    "CUDA 13.2": "nvidia",
    "ROCm 6.4": "amd",
    "ROCm 7.2": "amd",
}
# WSL exposes the GPU to Vulkan only through Mesa's Dozen (dzn) driver.
WSL_VULKAN_NOTE = "Needs Mesa's Dozen Vulkan driver in WSL"
XPU_DEVICE_NOTE = "Needs a supported Intel Arc or Core Ultra GPU"
VENDOR_NEEDS = {
    "nvidia": "Needs an NVIDIA GPU",
    "amd": "Needs an AMD GPU",
    "intel": "Needs an Intel GPU",
    "gpu": "Needs a GPU",
}


def _row(component, option, status, note=""):
    return {"component": component, "option": option, "status": status, "note": note}


def _vendor_ok(gpus, vendor):
    if vendor is None:
        return True
    if vendor == "gpu":
        return bool(gpus)
    return inventory.has_vendor(gpus, vendor)


def _unavailable_note(gpus, vendor, os_name, needs_os=None):
    """Why an option is missing: the OS rule first, then the vendor rule."""
    if needs_os and os_name not in needs_os:
        return {
            ("Windows",): "Windows only",
            ("Linux", "WSL"): "Linux and WSL only",
            ("Linux",): "Native Linux only",
        }.get(tuple(needs_os), "Not for this operating system")
    if not _vendor_ok(gpus, vendor):
        return VENDOR_NEEDS.get(vendor, "Not supported on this PC")
    return "Not supported on this PC"


OPENVINO_AMD_NOTE = "OpenVINO runs on Intel GPUs only; AMD graphics use ROCm or CPU"
OPENVINO_LEGACY_NOTE = "Needs Intel HD 500, UHD, Iris or Arc graphics or newer"


def image_unavailable_note(gpus, backend, os_name):
    if backend == "openvino":
        if os_name in ("Windows", "Linux") and inventory.has_vendor(gpus, "intel"):
            return OPENVINO_LEGACY_NOTE
        if os_name in ("Windows", "Linux") and inventory.has_vendor(gpus, "amd"):
            return OPENVINO_AMD_NOTE
        return _unavailable_note(gpus, "intel", os_name, ("Windows", "Linux"))
    if backend == "xpu" and os_name in ("Windows", "Linux", "WSL"):
        return XPU_DEVICE_NOTE
    return _unavailable_note(gpus, IMAGE_VENDORS[backend], os_name, ("Windows", "Linux", "WSL"))


def image_rows(gpus, system, os_name, installed, machine):
    kind = installed.get("kind")
    choices = set(inventory.image_backend_choices(gpus, system, installed, machine))
    rows = []
    for value in IMAGE_LABELS:
        label = IMAGE_LABELS[value]
        if value in choices:
            version = installed.get("openvino" if value == "openvino" else "torch")
            active = bool(version) if value == "openvino" else kind == value
            if value == "cpu" and not active:
                rows.append(
                    _row(COMPONENTS[0], label, "Available", "Any installed build runs on CPU")
                )
            else:
                rows.append(
                    _row(
                        COMPONENTS[0],
                        label,
                        "Installed" if active else "Available",
                        (version or "") if active else "",
                    )
                )
        else:
            note = image_unavailable_note(gpus, value, os_name)
            rows.append(_row(COMPONENTS[0], label, "Not available", note))
    return rows


def llama_rows(gpus, system, os_name, machine):
    from ruinedfooocus.backends.llama import llama_installer

    try:
        official = [
            choice
            for choice in llama_installer.backend_choices(system, machine)
            if choice != "Auto"
        ]
    except Exception:
        official = []
    usable = set(inventory.llm_backend_choices(gpus, system, machine))
    try:
        cached = set(inventory.llama_installed(system, machine))
    except Exception:
        cached = set()
    rows = []
    for choice in official:
        vendor = "nvidia" if "CUDA" in choice else LLAMA_VENDORS.get(choice)
        if choice == "SYCL" and choice not in usable and _vendor_ok(gpus, "intel"):
            rows.append(_row(COMPONENTS[1], choice, "Not available", XPU_DEVICE_NOTE))
            continue
        if choice in usable:
            note = WSL_VULKAN_NOTE if choice == "Vulkan" and os_name == "WSL" else ""
            rows.append(
                _row(COMPONENTS[1], choice, "Installed" if choice in cached else "Available", note)
            )
        else:
            rows.append(
                _row(
                    COMPONENTS[1], choice, "Not available", _unavailable_note(gpus, vendor, os_name)
                )
            )
    if not official:
        rows.append(_row(COMPONENTS[1], "CPU", "Not available", "No official build for this CPU"))
    return rows


def xllama_rows(gpus, system, os_name, machine):
    usable = set(inventory.xllamacpp_backend_choices(gpus, system, machine))
    installed = inventory.xllamacpp_installed()
    rows = []
    for choice in inventory.XLLAMACPP_INDEXES:
        vendor = XLLAMA_VENDORS[choice]
        if choice in usable:
            current = installed and installed.get("backend") == choice
            rows.append(
                _row(
                    COMPONENTS[2],
                    choice,
                    "Installed" if current else "Available",
                    installed["version"]
                    if current
                    else WSL_VULKAN_NOTE
                    if choice == "Vulkan" and os_name == "WSL"
                    else "",
                )
            )
        elif (
            choice.startswith("ROCm")
            and os_name in ("Linux", "WSL")
            and _vendor_ok(gpus, "amd")
            and inventory.rocm10_torch()
        ):
            rows.append(
                _row(COMPONENTS[2], choice, "Not available", "Conflicts with ROCm 10 PyTorch")
            )
        else:
            needs = ("Linux", "WSL") if choice.startswith("ROCm") else None
            rows.append(
                _row(
                    COMPONENTS[2],
                    choice,
                    "Not available",
                    _unavailable_note(gpus, vendor, os_name, needs),
                )
            )
    return rows
