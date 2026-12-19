"""Resolve optional SageAttention only after the image runtime is installed."""

import importlib
from importlib.metadata import version
import subprocess
import sys

from ruinedfooocus.packaging.hardware_inventory import installed_torch_kind


# Triton minor versions paired with PyTorch by triton-windows.
TRITON_MINOR = {
    "2.8": 4,
    "2.9": 5,
    "2.10": 6,
    "2.11": 6,
    "2.12": 7,
    "2.13": 7,
    "2.14": 8,
    "2.15": 9,
}


def supported():
    return sys.platform in ("win32", "linux") and installed_torch_kind() in ("cuda", "rocm")


def prepare_sage(args, *, install):
    if not (getattr(args, "_request_sage", False) or getattr(args, "use_sage_attention", False)):
        return
    from ruinedfooocus.backends.comfy.image_compute import _installed

    args.use_sage_attention = False
    if args.cpu or not supported():
        print("Sage attention requires CUDA or ROCm. Using Auto.")
        return
    packages = []
    if not _installed("sageattention"):
        packages.append("sageattention==1.0.6")
    if not _installed("triton"):
        torch_version = ".".join(version("torch").split(".")[:2])
        minor = TRITON_MINOR.get(torch_version)
        if minor is None:
            print(f"Install matching Triton for Torch {torch_version} to use Sage. Using Auto.")
            return
        name = "triton-windows" if sys.platform == "win32" else "triton"
        packages.append(f"{name}>=3.{minor},<3.{minor + 1}")
    if packages and not install:
        print(
            "Sage needs "
            + ", ".join(packages)
            + ". Restart online with installs enabled. Using Auto."
        )
        return
    try:
        if packages:
            print("Installing " + ", ".join(packages), flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--only-binary=:all:",
                    "--no-deps",
                    *packages,
                ],
                check=True,
            )
            importlib.invalidate_caches()
        # Import in a child so the launcher can still set GPU masks before Torch loads.
        subprocess.run(
            [sys.executable, "-c", "from sageattention import sageattn"],
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Sage attention setup failed ({error}). Using Auto.")
        return
    args.use_sage_attention = True
