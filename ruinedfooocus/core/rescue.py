"""Finished results the output folder could not take: a full or read-only drive.

They cost minutes of work, so they are written to RF's own outputs or to a folder of the
user's account on the system drive instead, and the page says where."""

import os
from pathlib import Path
import sys

FOLDER = "RuinedFooocus-results"
# Files saved elsewhere since the start: the page may show them (integrations/media_paths).
rescued: set[Path] = set()


def account_folder() -> Path:
    """Not the system's temporary folder: a restart may empty that one."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return Path(base or Path.home() / "AppData" / "Local") / FOLDER
    base = os.environ.get("XDG_DATA_HOME")
    return Path(base or Path.home() / ".local" / "share") / FOLDER


def places() -> list[Path]:
    from ruinedfooocus.core.paths import data_path

    return [data_path("outputs"), account_folder()]


def served_paths() -> list[Path]:
    """What the page may show besides the output folder."""
    return [*rescued, *(place for place in places() if place.is_dir())]


def told(path) -> str:
    """The sentence for the page, and the file on the next line."""
    from ruinedfooocus.core.translation_manager import localize

    text = localize(
        "The output folder could not take this result: its drive is full or read-only. "
        "It is saved here instead:"
    )
    return f"{text}\n{path}"


def _write(write, target):
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        write(target)
    except OSError:
        try:
            target.unlink(missing_ok=True)  # Half a file.
        except OSError:
            pass
        raise


def save(write, target, *, kept=None, tell=lambda text: None) -> Path:
    """``write(path)`` the result to ``target``, or to the first other place that takes it.

    ``kept`` is a file that already holds the result: where no place takes it, it stays and
    is the result. ``tell`` gets a text when it is not where the user expects it."""
    from ruinedfooocus.core.media_files import flush_result

    target = Path(target)
    try:
        _write(write, target)
        flush_result(target)
        return target
    except OSError as error:
        print(f"Could not save {target.name}: {error}", flush=True)
        if kept is not None and not Path(kept).exists():
            raise  # Moved after all: nothing is left to write.
        failure = error
    for place in places():
        other = place / target.name
        if other == target:
            continue
        try:
            _write(write, other)
        except OSError as error:
            print(f"Could not save it in {place} either: {error}", flush=True)
            continue
        flush_result(other)
        break
    else:
        if kept is None:
            raise failure
        other = Path(kept)
    rescued.add(other.resolve())
    print(f"Saved as {other}", flush=True)
    tell(told(other))
    return other
