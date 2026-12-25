"""Whether the chosen AMD or Intel PyTorch can go on this PC, and what happens if not.

A choice RF made itself never stops the start: when the GPU cannot be used, the reason and
what to update are printed and images run on the CPU. Only a choice the user gave for this
start (--rocm10, --legacy, --cuda-nightly or TORCH_PLATFORM) stops with that text instead.
"""

from dataclasses import dataclass
import os
import re

from ruinedfooocus.packaging.runtime_bundles import python_bundle_supported

NAMES = {"rocm10.2": "ROCm (AMD)", "xpu": "XPU (Intel)"}


@dataclass(frozen=True)
class Admission:
    """The adapter to install for; ``refused`` says why nothing should be installed."""

    adapters: tuple = ()
    adapter: dict | None = None
    hardware: bool | None = None
    driver: bool | None = None
    evidence: tuple = ()
    refused: str = ""

    @property
    def trial(self):
        return not self.refused and not (self.hardware is True and self.driver is True)


def explicit_choice(args):
    """Whether the user named the GPU runtime for this start."""
    return bool(
        any(getattr(args, name, False) for name in ("rocm10", "cuda_nightly", "legacy"))
        or getattr(args, "_user_torch_platform", None)
    )


def _evidence(os_platform, platform_name, matching, wsl):
    from ruinedfooocus.packaging import vendor_admission as vendor

    if os_platform == "Windows":
        return matching, vendor.windows_recipe_evidence(
            platform_name, matching, vendor.windows_driver_inventory()
        )
    visible = vendor.guest_device_inventory(matching) if wsl else None
    if wsl:
        matching = [
            dict(item, guest_available=visible.get(item["adapter_id"])) for item in matching
        ]
    return matching, vendor.linux_recipe_evidence(
        platform_name,
        matching,
        vendor.linux_platform_inventory(),
        wsl=wsl,
        host_inventory=vendor.windows_driver_inventory() if wsl else None,
        guest_visible=visible,
    )


def admit(os_platform, platform_name, adapters, *, rocm_args=(), wsl=False):
    """What is known about running ``platform_name`` on this PC's GPUs."""
    from ruinedfooocus.packaging import vendor_admission as vendor

    name = NAMES.get(platform_name, platform_name)
    if python_bundle_supported(platform_name) is False:
        return Admission(tuple(adapters), refused=f"{name} needs Python 3.11 to 3.14.")
    maker = "intel" if platform_name == "xpu" else "amd"
    matching = [item for item in adapters if item.get("vendor") == maker]
    others = [item for item in adapters if item.get("vendor") != maker]
    if os_platform == "Linux":
        targets = tuple(dict.fromkeys(re.findall(r"device-(gfx[0-9a-f]+)", " ".join(rocm_args))))
        matching = vendor.linux_image_adapters(matching, amd_targets=targets)
    matching, evidence = _evidence(os_platform, platform_name, matching, wsl)
    selected, hardware, driver = vendor.select_installer_adapter(matching, evidence)
    adapters = [*others, *matching]
    if selected is None:
        return Admission(tuple(adapters), refused=f"No GPU for {name} was found.")
    if not any(item["adapter_id"] == selected["adapter_id"] for item in adapters):
        adapters.append(selected)
    refused = ""
    if hardware is False or driver is False:
        origin = selected.get("inventory_adapter_id", selected["adapter_id"])
        reasons = next(row["reasons"] for row in evidence if row["adapter_id"] == origin)
        refused = f"{name} cannot run here. " + ". ".join(reasons) + "."
    return Admission(tuple(adapters), selected, hardware, driver, tuple(evidence), refused)


def use_cpu(args, reason, *, explicit=False):
    """Run this start's images on the CPU because of ``reason``; returns "cpu".
    A runtime the user asked for by name stops instead."""
    if explicit:
        raise SystemExit(f"{reason}\nTo start on the CPU instead, use --cpu.")
    from ruinedfooocus.core.device_fallback import warn_cpu_fallback

    warn_cpu_fallback("ComfyUI image processing", reason)
    args.cpu = True
    os.environ["TORCH_PLATFORM"] = "cpu"
    return "cpu"


def installed_gpu_problem(os_platform):
    """Why the installed AMD or Intel PyTorch cannot use its GPU, or None.

    None as well when its packages are damaged: then an install repairs them. A GPU that
    is only hidden is no problem either; the image runtime reports that itself.
    """
    from ruinedfooocus.packaging import runtime_support
    from ruinedfooocus.packaging.hardware_inventory import installed_torch_kind

    kind = installed_torch_kind()
    try:
        if kind == "rocm":
            runtime_support.inspect_installed_rocm(os_platform)
        elif kind == "xpu":
            runtime_support.inspect_installed_xpu()
    except runtime_support.GpuUnusable as error:
        return str(error)
    return None


def unusable(platform_name):
    return (
        f"The installed {platform_name} PyTorch cannot use this GPU. "
        "Update the graphics driver and start again"
    )


def cuda_bundle_installed(platform_name):
    """Whether exactly the CUDA PyTorch RF would install is there and loads."""
    from importlib.metadata import PackageNotFoundError, version

    from ruinedfooocus.packaging.cuda_selection import CUDA_PACKAGES
    from ruinedfooocus.packaging.runtime_support import torch_packages_work

    wanted = CUDA_PACKAGES.get(platform_name, (None,))[0]
    try:
        installed = version("torch")
    except PackageNotFoundError:
        return False
    return installed == f"{wanted}+{platform_name}" and torch_packages_work()


def installed_result(platform_name, os_platform):
    """Why the GPU packages that were just installed do not work, or None."""
    from ruinedfooocus.packaging import runtime_support

    try:
        if platform_name.startswith("cu"):
            actual = runtime_support.inspect_installed_cuda(os_platform)
            works = actual and runtime_support.installed_cuda_platform(actual) == platform_name
        elif platform_name.startswith("rocm"):
            works = runtime_support.inspect_installed_rocm(os_platform)
        elif platform_name == "xpu":
            # An Intel GPU that PyTorch does not see is reported by the image runtime.
            works = runtime_support.inspect_installed_xpu() or runtime_support.torch_packages_work()
        else:
            return None
    except runtime_support.GpuUnusable as error:
        return str(error)
    if works:
        return None
    if runtime_support.torch_packages_work():
        return unusable(platform_name)
    raise SystemExit(
        f"The {platform_name} packages were installed, but PyTorch does not load. "
        "Start RuinedFooocus once with --repair (in the desktop app: Repair and restart)."
    )
