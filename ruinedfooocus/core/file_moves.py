"""Move a file or folder without ever leaving a second copy behind."""

import errno
import os
from pathlib import Path
import shutil

ERROR_NOT_SAME_DEVICE = 17


def _other_drive(error):
    return error.errno == errno.EXDEV or getattr(error, "winerror", None) == ERROR_NOT_SAME_DEVICE


def move(source, target):
    """Rename on the same drive; copy, then remove, only when the drives differ.

    ``shutil.move`` also copies when a rename fails because the file is in use: Windows
    then refuses to delete the original, and a 19.5 GB model stayed in two places. Here
    a file in use raises and stays where it was."""
    from ruinedfooocus.core.media_files import flush_result

    source, target = Path(source), Path(target)
    try:
        os.replace(source, target)
        return
    except OSError as error:
        if not _other_drive(error):
            raise
    if source.is_dir():
        shutil.move(str(source), str(target))
        return
    part = target.with_name(target.name + ".moving")
    try:
        shutil.copy2(source, part)
        # On the disk before the original goes: a power cut would leave neither.
        flush_result(part)
        # Its final name first: a power cut in between leaves two whole files, not one that
        # no list of models recognises.
        existed = target.exists()
        os.replace(part, target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    try:
        source.unlink()
    except OSError:
        if not existed:  # In use: it stays where it was, and only there.
            target.unlink(missing_ok=True)
        raise


# What a drive without hard links answers (exFAT, FAT, some network shares).
_NO_LINKS = {
    code
    for name in ("EPERM", "EACCES", "ENOSYS", "ENOTSUP", "EOPNOTSUPP", "EINVAL", "EMLINK")
    if (code := getattr(errno, name, None)) is not None
}


def publish(source, target):
    """Give a finished file its final name, never in place of another file. Both are on
    one drive; elsewhere this raises, as a rename does."""
    if os.name == "nt":
        os.rename(source, target)  # Windows refuses when the target exists.
        return
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno not in _NO_LINKS:
            raise
        # A POSIX rename replaces its target: take the name first, then rename over it.
        os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
        try:
            os.replace(source, target)
        except BaseException:
            os.unlink(target)
            raise
    else:
        os.unlink(source)
