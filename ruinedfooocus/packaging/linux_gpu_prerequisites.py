"""Host prerequisites for GPU JIT kernels; no accelerator imports or probes."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig


def ensure_gpu_jit_toolchain(*, enabled):
    """Install the C compiler and Python headers Triton builds some GPU kernels with.
    A PC where that is not possible starts all the same and is told the command."""
    if not enabled or sys.platform != "linux":
        return
    from importlib.util import find_spec

    if find_spec("triton") is None:
        return
    packages = _missing()
    if not packages:
        return
    wanted = " ".join(packages)
    if shutil.which("apt-get"):
        command = f"sudo apt-get install {wanted}"
        print(f"Installing GPU JIT prerequisites (administrator access required): {wanted}")
        if _apt_install(packages) and not _missing():
            return
    else:
        command = f"install what your distribution calls {wanted}"
    print(
        "Some models can fail on this GPU: a C compiler or the headers of "
        f"{sys.executable} are missing. To add them: {command}, then start again.",
        flush=True,
    )


def _missing():
    compiler = os.environ.get("CC")
    found = shutil.which(compiler) if compiler else shutil.which("gcc") or shutil.which("clang")
    headers = Path(sysconfig.get_path("include")) / "Python.h"
    packages = [] if found else ["gcc", "libc6-dev"]
    if not headers.is_file():
        packages.append(f"python{sys.version_info.major}.{sys.version_info.minor}-dev")
    return packages


def _apt_install(packages):
    if getattr(os, "geteuid", lambda: 0)() == 0:
        elevate = []
    elif sys.stdin is not None and sys.stdin.isatty():
        elevate = ["sudo"]
    else:
        # The desktop app has no terminal to type a password in: only without one.
        elevate = ["sudo", "-n"]
    try:
        subprocess.run([*elevate, "apt-get", "update"], check=True)
        subprocess.run([*elevate, "apt-get", "install", "-y", *packages], check=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    return True
