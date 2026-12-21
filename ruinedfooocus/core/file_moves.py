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
        source.unlink()
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, target)
