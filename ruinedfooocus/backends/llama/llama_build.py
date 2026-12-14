"""Optional, isolated Linux CUDA build of the pinned native chat runtime."""

import json
import os
import platform
import subprocess
import threading
import time


LABEL = "CUDA (local build)"
TOOLKIT = "13.5.0"
_build_lock = threading.Lock()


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


def _run(command, stage, log_path, env):
    """Yield bounded log tails, including when a compiler is quiet for a while."""
    from ruinedfooocus.core.child_process import start_process

    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n" + stage + "\n")
        log.flush()
        process, _ = start_process(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            while process.poll() is None:
                with log_path.open("rb") as source:
                    source.seek(max(0, log_path.stat().st_size - 4000))
                    tail = source.read().decode("utf-8", errors="replace")
                yield stage + "\n\n" + tail
                time.sleep(1)
            if process.returncode:
                raise RuntimeError(f"{stage} failed. See {log_path}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    # A compiler that ignores termination must not outlive the build lock.
                    process.kill()
                    process.wait(timeout=15)
