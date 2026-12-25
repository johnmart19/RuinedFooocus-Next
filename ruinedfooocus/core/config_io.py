"""Write configuration without truncating the last working file on failure."""

import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile


def save_json(path, data, *, mode=None):
    save_bytes(path, json.dumps(data, indent=2, allow_nan=False).encode("utf-8"), mode=mode)


def save_bytes(path, data, *, mode=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        if mode is not None and os.name == "posix":
            os.chmod(temporary, mode)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def try_save_json(path, data) -> bool:
    """For what RF writes on its own while it starts: a full or read-only drive must not keep
    it from starting. What the user saves goes through ``save_json`` and says what failed."""
    try:
        save_json(path, data)
        return True
    except OSError as error:
        print(f"{Path(path).name} could not be saved ({error}). RF goes on without.", flush=True)
        return False


def load_json(path, fallback):
    """The JSON object in a settings file, or ``fallback`` when there is none.

    A damaged file (a power cut, a wrong edit) must not stop RF from starting: it is kept
    beside the original as ``name.damaged-<time>`` and RF goes on with its defaults."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, type(fallback)):
            return data
        problem = f"it holds a {type(data).__name__}"
    except FileNotFoundError:
        return fallback
    except ValueError as error:  # Not JSON, or not text.
        problem = str(error)
    kept = path.with_name(f"{path.name}.damaged-{time.strftime('%Y%m%d-%H%M%S')}")
    try:
        os.replace(path, kept)
        print(f"{path.name} is damaged ({problem}). RF uses its defaults; the file is {kept}.")
    except OSError:
        print(f"{path.name} is damaged ({problem}). RF uses its defaults.")
    return fallback


def answer_json(response, source):
    """The JSON a web service answered with. An empty or broken answer (a proxy page, a cut
    connection) says who sent it instead of "Expecting value: line 1 column 1"."""
    from requests.exceptions import InvalidJSONError

    try:
        return response.json()
    except ValueError as error:
        raise InvalidJSONError(
            f"{source} sent an unreadable answer. Check the connection and try again."
        ) from error
