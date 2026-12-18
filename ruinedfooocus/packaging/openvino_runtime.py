"""Optional OpenVINO wheel used by the ComfyUI image denoiser."""

import importlib.metadata

VERSION = "2026.5.1"


def installed_version():
    try:
        version = importlib.metadata.version("openvino")
    except importlib.metadata.PackageNotFoundError:
        return None
    return version if version == VERSION else None
