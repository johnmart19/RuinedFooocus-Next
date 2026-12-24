"""Deleting the user's files so that they can come back: the Recycle Bin of Windows, the
trash folder of a Linux desktop (freedesktop.org's trash specification)."""

import os
import sys
from pathlib import Path

# Windows' shell refuses longer paths, whatever the long path setting says.
_SHELL_PATH = 259


def can_recycle(path) -> bool:
    """Whether the file can go to the bin. A network or USB drive has none: Windows would
    delete the file for good without a word."""
    path = Path(path)
    if sys.platform == "win32":
        import ctypes

        fixed = 3
        root = path.resolve().anchor
        return (
            len(str(path)) <= _SHELL_PATH
            and ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(root)) == fixed
        )
    if not sys.platform.startswith("linux"):
        return False
    home = _trash()
    try:  # Another drive would mean copying the file, and has a trash of its own.
        existing = next(folder for folder in (home, *home.parents) if folder.exists())
        return os.access(existing, os.W_OK) and existing.stat().st_dev == path.stat().st_dev
    except (OSError, StopIteration):
        return False


def recycle(path) -> None:
    """Move a file to the bin. Raises OSError when it stays where it is."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if sys.platform == "win32":
        _recycle_windows(path)
    else:
        _recycle_linux(path)


def _recycle_windows(path):
    import ctypes
    from ctypes import wintypes

    class Operation(ctypes.Structure):
        _fields_ = (
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", ctypes.c_void_p),
            ("pTo", ctypes.c_void_p),
            ("fFlags", ctypes.c_ushort),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        )

    # The list of files ends with an empty one.
    names = ctypes.create_unicode_buffer(str(path) + "\0")
    delete, silent, no_questions, to_the_bin, no_messages = 3, 0x4, 0x10, 0x40, 0x400
    operation = Operation(
        None,
        delete,
        ctypes.cast(names, ctypes.c_void_p),
        None,
        silent | no_questions | to_the_bin | no_messages,
        False,
        None,
        None,
    )
    code = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    if code or operation.fAnyOperationsAborted or path.exists():
        raise OSError(f"it is open in another program (Windows code {code})")


def _trash() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "Trash"


def _recycle_linux(path):
    from datetime import datetime
    from urllib.parse import quote

    files, info = _trash() / "files", _trash() / "info"
    for folder in (files, info):
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = path.absolute()
    note = (
        f"[Trash Info]\nPath={quote(str(path))}\n"
        f"DeletionDate={datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}\n"
    )
    number = 1
    while True:
        name = path.name if number == 1 else f"{path.stem}.{number}{path.suffix}"
        record = info / f"{name}.trashinfo"
        try:
            with record.open("x", encoding="utf-8") as out:  # Reserves the name.
                out.write(note)
        except FileExistsError:
            number += 1
            continue
        if (files / name).exists():  # Left without its record: its name stays taken.
            record.unlink()
            number += 1
            continue
        break
    try:
        os.rename(path, files / name)
    except OSError:
        record.unlink(missing_ok=True)
        raise
