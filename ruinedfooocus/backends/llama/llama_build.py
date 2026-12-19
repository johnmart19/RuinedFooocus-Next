"""Optional, isolated Linux CUDA build of the pinned native chat runtime."""

import json
import os
import platform


LABEL = "CUDA (local build)"
TOOLKIT = "13.5.0"


def build_capabilities():
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        return []
    from ruinedfooocus.packaging.cuda_selection import nvidia_devices

    try:
        capabilities, driver = nvidia_devices()
        if (
            capabilities
            and driver
            and driver >= tuple(int(part) for part in TOOLKIT.split(".")[:2])
            and min(capabilities) >= 7.5
        ):
            return sorted({str(round(value * 10)) for value in capabilities})
    except (OSError, RuntimeError):
        pass
    return []


def build_root():
    from ruinedfooocus.backends.llama.llama_installer import VERSION

    from ruinedfooocus.core.native_runtime_paths import native_runtime_root

    return native_runtime_root("llama.cpp", VERSION, "local-cuda")


def built_server():
    from ruinedfooocus.backends.llama.llama_installer import VERSION

    root = build_root()
    try:
        data = json.loads((root / "ready.json").read_text())
        executable = root / "bin/llama-server"
        architectures = build_capabilities()
        toolkit = next(
            (root / "build-work/tools").glob("lib/python*/site-packages/nvidia/cu13"), None
        )
        if (
            data["version"] == VERSION
            and data["toolkit"] == TOOLKIT
            and architectures
            and set(architectures) <= set(data["architectures"])
            and toolkit
            and all(
                (toolkit / f"lib/lib{name}.so.13").is_file()
                for name in ("cudart", "cublas", "cublasLt")
            )
            and executable.is_file()
            and os.access(executable, os.X_OK)
        ):
            return executable
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None
