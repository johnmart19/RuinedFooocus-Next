"""Integrated Intel and AMD GPUs, and which of them OpenVINO's GPU plugin can run.

Works from the PCI vendor/device ID and the adapter name that every detection
path already has (PCI scan on Linux, ``Win32_VideoController`` on Windows and
from WSL), so it needs no driver query and imports nothing heavy.

OpenVINO's GPU plugin is Intel-only: AMD integrated graphics (Radeon 680M/780M/
880M, 8060S...) get no OpenVINO GPU route, only ROCm where AMD supports the GFX
target, or the CPU.
"""

INTEL, AMD = "8086", "1002"

# Intel discrete GPUs: DG1, Arc Alchemist (DG2), Arc Battlemage, Ponte Vecchio.
_INTEL_DISCRETE_PREFIXES = ("56", "e2", "0bd")
_INTEL_DISCRETE_IDS = {"4905", "4906", "4907", "4908", "4909"}
# Intel graphics before Gen9 (Skylake): OpenVINO's GPU plugin does not support them.
_INTEL_LEGACY_PREFIXES = ("00", "01", "04", "0a", "0c", "0d", "0f", "16", "22", "a0")

# AMD APU graphics by PCI device ID (Kaveri to Strix Halo).
_AMD_APU_IDS = {
    "1304", "1305", "1306", "1307", "1309", "130a", "130b", "130c", "130d", "130e",
    "130f", "1310", "1311", "1312", "1313", "1315", "1316", "1317", "1318", "131b",
    "131c", "131d", "9830", "9831", "9832", "9833", "9834", "9835", "9836", "9837",
    "9838", "9839", "983a", "983b", "983c", "983d", "9850", "9851", "9852", "9853",
    "9854", "9855", "9856", "9857", "9858", "9859", "985a", "985b", "985c", "985d",
    "985e", "985f", "9874", "98e4", "15dd", "15d8", "1636", "1638", "164c", "15e7",
    "1681", "164d", "15bf", "15c8", "1900", "1901", "164e", "13c0", "150e", "1586",
    "1114", "1506", "163f", "13fe",
}  # fmt: skip
# Words in APU names (PCI database code names and Windows marketing names).
_AMD_APU_WORDS = (
    "raven", "picasso", "renoir", "lucienne", "cezanne", "barcelo", "rembrandt",
    "phoenix", "hawk point", "raphael", "granite ridge", "strix", "krackan",
    "mendocino", "van gogh", "stoney", "carrizo", "kaveri", "kabini", "mullins",
    "radeon graphics", "radeon(tm) graphics", "radeon vega", "vega mobile",
    "610m", "660m", "680m", "740m", "760m", "780m", "820m", "840m", "860m",
    "880m", "890m", "8040s", "8050s", "8060s",
)  # fmt: skip
_AMD_DISCRETE_WORDS = ("radeon rx", "radeon pro", "instinct", "firepro", "radeon vii")


# Intel code names by device ID, for adapters whose OS name is generic
# ("Intel(R) Graphics"): PyTorch XPU eligibility is decided by family.
_INTEL_FAMILY_IDS = {
    "Meteor Lake": {"7d40", "7d45", "7d55", "7d60", "7dd5"},
    "Arrow Lake": {"7d41", "7d51", "7d67", "7dd1"},
}
_INTEL_FAMILY_PREFIXES = {"64": "Lunar Lake", "b0": "Panther Lake"}


def intel_family(device):
    """Intel code name for a PCI device ID where RF's GPU rules depend on it, else None."""
    device = str(device or "").lower()
    for family, ids in _INTEL_FAMILY_IDS.items():
        if device in ids:
            return family
    return _INTEL_FAMILY_PREFIXES.get(device[:2])


def _ids(gpu):
    vendor, _, device = str(gpu.get("pci_id") or "").lower().partition(":")
    return vendor, device


def is_integrated(gpu):
    """True for an Intel or AMD integrated GPU, False for a discrete one, None if unknown."""
    vendor, device = _ids(gpu)
    name = str(gpu.get("name") or "").lower()
    if vendor == INTEL or gpu.get("vendor") == "intel":
        if not device:
            return None
        return not (device in _INTEL_DISCRETE_IDS or device.startswith(_INTEL_DISCRETE_PREFIXES))
    if vendor == AMD or gpu.get("vendor") == "amd":
        if device in _AMD_APU_IDS:
            return True
        if any(word in name for word in _AMD_DISCRETE_WORDS):
            return False
        if any(word in name for word in _AMD_APU_WORDS):
            return True
        return False if device else None
    if gpu.get("vendor") == "nvidia":
        return False
    return None


def openvino_gpu_supported(gpu):
    """An Intel GPU from Gen9 (Skylake) on, which OpenVINO's GPU plugin runs."""
    vendor, device = _ids(gpu)
    if vendor != INTEL or not device:
        return False
    return not device.startswith(_INTEL_LEGACY_PREFIXES)


def automatic_openvino(gpus):
    """Automatic image backend: OpenVINO on an Intel iGPU when no other GPU route applies.

    A discrete NVIDIA or AMD card, an AMD APU (ROCm or CPU) or an Intel GPU with
    PyTorch XPU support keeps its own route.
    """
    from ruinedfooocus.packaging.vendor_admission import xpu_device_family_supported

    if any(gpu.get("vendor") in ("nvidia", "amd") for gpu in gpus):
        return False
    intel = [gpu for gpu in gpus if gpu.get("vendor") == "intel"]
    if any(xpu_device_family_supported(gpu.get("name", "")) for gpu in intel):
        return False
    return any(is_integrated(gpu) and openvino_gpu_supported(gpu) for gpu in intel)


def chat_prefers_cpu(gpus):
    """Automatic Chat on an Intel iGPU without XPU: the CPU build generates faster.

    Measured on Iris Xe (i5-1135G7) with Qwen3.5-4B Q4_K_M and official llama.cpp:
    CPU 6.8 tokens/s generation, Vulkan 3.8 (5.9 with the weights on the CPU);
    Vulkan reads prompts faster (99 against 57 tokens/s), but replies dominate
    a chat turn.
    """
    from ruinedfooocus.packaging.vendor_admission import xpu_device_family_supported

    if not gpus or any(gpu.get("vendor") != "intel" for gpu in gpus):
        return False
    return all(
        is_integrated(gpu) and not xpu_device_family_supported(gpu.get("name", "")) for gpu in gpus
    )


def openvino_gpu_available():
    """(available, device name or reason), asking the installed OpenVINO runtime."""
    try:
        import openvino

        core = openvino.Core()
        devices = [device for device in core.available_devices if device.split(".")[0] == "GPU"]
        if not devices:
            return False, "OpenVINO found no GPU (is the Intel graphics driver installed?)"
        return True, core.get_property(devices[0], "FULL_DEVICE_NAME")
    except Exception as error:  # noqa: BLE001 - any runtime failure means CPU
        return False, f"OpenVINO could not start ({error})"
