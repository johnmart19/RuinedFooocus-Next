"""What a failure means for the user, and what to do about it.

Each answer begins with a fixed sentence (translated on the page, see
``frontend/src/lib/errorWords.ts``); what else is known follows on a line of its own.
The console keeps the whole story."""

import errno

from ruinedfooocus.core.translation_manager import localize

DEVICE_FAILURES = (
    "unspecified launch failure",
    "hiperrorlaunchfailure",
    "hiperrorillegaladdress",
    "illegal memory access was encountered",
    "device-side assert triggered",
    "dxgi_error_device_removed",
    "dxgi_error_device_hung",
)
# Windows' numbers for a full drive (ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL).
_FULL_WINDOWS = (39, 112)
_FULL_WORDS = ("no space left on device", "database or disk is full", "disk quota exceeded")
_DAMAGED_WORDS = (
    # Truncated or damaged model files (partial downloads, interrupted copies).
    "metadataincompletebuffer",
    "headertoolarge",
    "invalidheader",
    "incomplete metadata",
    "error while deserializing header",
    "failed finding central directory",
    "unexpected end of file",
    "file not fully covered",
)


def device_failed(error):
    """Whether the graphics driver gave up: only a restart of RF helps then."""
    return any(message in str(error).lower() for message in DEVICE_FAILURES)


def _causes(error):
    """The failure and what led to it (an engine wraps the system's own error)."""
    seen = []
    while isinstance(error, BaseException) and error not in seen:
        seen.append(error)
        error = error.__cause__ or error.__context__
    return seen


def disk_full(error):
    """Whether a drive had no room left."""
    return any(
        getattr(one, "errno", None) in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
        or getattr(one, "winerror", None) in _FULL_WINDOWS
        or any(words in str(one).lower() for words in _FULL_WORDS)
        for one in _causes(error)
    )


def full_disk_text(detail=""):
    text = localize("The drive is full. Free some space, then try again.")
    return f"{text}\n{detail}" if detail else text


def connection_lost_text():
    return localize("The connection was lost. Check your internet connection, then try again.")


def describe_error(error):
    detail = str(error).strip()
    lowered = f"{type(error).__name__}: {detail}".lower()
    if device_failed(detail):
        text = localize(
            "The graphics card stopped responding. Restart RuinedFooocus before generating again."
        )
    elif disk_full(error):
        # Its own words where they say how much is missing.
        return detail if detail.startswith(full_disk_text()) else full_disk_text()
    elif "out of memory" in lowered or "outofmemory" in lowered or isinstance(error, MemoryError):
        return localize(
            "There was not enough memory. Choose a smaller size or a smaller model, then try again."
        )
    elif getattr(error, "readable", False) or isinstance(error, ValueError):
        return detail or type(error).__name__
    elif "timeout" in lowered or "timed out" in lowered:
        text = localize("The operation timed out. Check the connection, then try again.")
    elif "could not detect model type" in lowered:
        text = localize(
            "This file is not a supported image checkpoint: its model type was not recognized. "
            "LoRAs, VAEs, text encoders and ControlNets belong in their own model folders."
        )
        detail = detail.splitlines()[0]
    elif any(message in lowered for message in _DAMAGED_WORDS):
        text = localize(
            "A model file is incomplete or damaged, often from a power cut or an interrupted "
            "download. Delete it, then download it again."
        )
    elif isinstance(error, PermissionError):
        text = localize(
            "RuinedFooocus may not write or open this file. Check that it is not read-only and "
            "not open in another program."
        )
    else:
        text = localize("The operation failed. You can try again or choose another model.")
        detail = detail or type(error).__name__
    return f"{text}\n{detail}" if detail else text
