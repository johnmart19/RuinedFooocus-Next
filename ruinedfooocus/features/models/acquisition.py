"""Free disk space for a model destination that may not exist yet."""

from pathlib import Path
import shutil


def _space(path):
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free
