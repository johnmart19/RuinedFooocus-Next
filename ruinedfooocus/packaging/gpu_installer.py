"""PyTorch and llama.cpp package selection."""

import importlib.metadata
import sys

from ruinedfooocus.packaging.runtime_support import installed_rocm_platform
from ruinedfooocus.packaging.runtime_support import installed_cuda_platform
from ruinedfooocus.packaging.runtime_bundles import bundle_for


def preserve_installed_cuda(bundle, torch_platform, reinstall=False):
    from packaging.version import Version

    return bool(
        bundle
        and not reinstall
        and installed_cuda_platform(bundle) == torch_platform
        and Version(bundle["versions"]["torch"]) >= Version("2.6.0")
    )


def installed_torch_constraints():
    versions = {}
    packages = ["torch", "torchvision"]
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    # Keep the wheel-owned vendor runtime closure, not just the visible
    # Torch companions. An overlay must not upgrade HIP/CUDA libraries behind
    # an unchanged Torch version or redirect them to an older system SDK.
    for distribution in importlib.metadata.distributions():
        name = (distribution.metadata.get("Name") or "").lower().replace("_", "-")
        if name.startswith(("rocm-sdk-", "nvidia-", "pytorch-triton", "triton")) or name == "rocm":
            versions[name] = distribution.version
    return {"versions": versions} if versions else None


def preserve_installed_rocm(installed_rocm, torch_platform, reinstall=False):
    if not installed_rocm or reinstall:
        return False
    # An explicit different ROCm version is a request to change environments.
    return torch_platform == installed_rocm_platform(installed_rocm)


def torch_install_commands(torchruntime, torch_platform, os_platform, nightly=False):
    if torch_platform == "xpu" and sys.version_info[:2] < bundle_for("xpu").python_min:
        raise RuntimeError("Intel XPU PyTorch wheels need Python 3.11 or newer.")
    if torch_platform in ("cpu", "xpu"):
        # Pinned like CUDA/ROCm; torchruntime would install the newest XPU wheels.
        bundle = bundle_for(torch_platform)
        return [
            [
                f"torch=={bundle.torch}",
                f"torchvision=={bundle.vision}",
                "--index-url",
                bundle.index,
            ]
        ]
    if torch_platform == "directml":
        raise RuntimeError(
            "PyTorch DirectML (torch-directml) has been removed. Use CUDA (NVIDIA), ROCm (AMD), XPU (Intel), or CPU."
        )
    if torch_platform == "cu124" and not (3, 10) <= sys.version_info[:2] <= (3, 13):
        raise RuntimeError(
            "CUDA 12.4 requires Python 3.10–3.13 in RuinedFooocus. Use Python 3.10 or 3.12 for GTX 1080 Ti."
        )
    # Keep the selected CUDA runtime: newer wheels may drop older GPU support.
    from ruinedfooocus.packaging.cuda_selection import (
        CUDA_PACKAGES,
        cuda_index,
        cuda_wheels_available,
        validate_cuda_runtime,
    )

    if os_platform not in ("Windows", "Linux") or torch_platform not in (*CUDA_PACKAGES, "cu134"):
        return torchruntime.installer.get_install_commands(torch_platform, [])
    validate_cuda_runtime(torch_platform, nightly=nightly)
    if not cuda_wheels_available(torch_platform, nightly=nightly):
        raise RuntimeError(
            f"No {torch_platform} wheel bundle matches Python {sys.version.split()[0]} and this OS/CPU architecture."
        )
    if nightly:
        return [
            [
                "--pre",
                "--upgrade",
                "--force-reinstall",
                "--only-binary=:all:",
                "torch",
                "torchvision",
                "--index-url",
                cuda_index(torch_platform, nightly),
            ],
        ]
    torch, vision = CUDA_PACKAGES[torch_platform]
    packages = [f"torch=={torch}+{torch_platform}", f"torchvision=={vision}+{torch_platform}"]
    commands = [packages + ["--index-url", f"https://download.pytorch.org/whl/{torch_platform}"]]
    # Windows Triton is optional; an unbounded version breaks older torch builds.
    return commands
