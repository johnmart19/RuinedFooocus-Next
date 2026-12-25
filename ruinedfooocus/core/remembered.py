"""Answers that only change with RF, ComfyUI, its templates or a model file, kept between
starts. Working them out again took most of the time until the page showed something: every
workflow was converted, and libraries were imported only to name the models.

Off until the server calls ``activate``; a change to one of ``sources`` forgets everything."""

import functools
import json
import logging
import threading
from pathlib import Path

LIMIT = 4000
SAVE_AFTER = 5.0
_lock = threading.Lock()
_state: dict = {"file": None, "stamp": None, "answers": {}, "timer": None}


def sources():
    """The files the answers come from; reading their dates takes a few milliseconds."""
    from ruinedfooocus.backends.comfy import workflow_templates
    from ruinedfooocus.core.paths import APP_ROOT

    package = Path(__file__).resolve().parents[1]
    comfy = APP_ROOT / "repositories" / "ComfyUI"
    files = [
        *(package / "backends" / "comfy").glob("*.py"),
        *(
            file
            for folder in ("models", "generation", "chat")
            for file in (package / "features" / folder).glob("*.py")
        ),
        package / "resources" / "comfy_template_classes.json",
        # Whole folders: samplers, node inputs and size grids come from many files, and an
        # update between two releases leaves the version as it was.
        *comfy.glob("*.py"),
        *(comfy / "comfy").glob("*.py"),
        *(comfy / "comfy_extras").glob("*.py"),
        *(comfy / "comfy_api" / "latest").glob("*.py"),
    ]
    for root, _ in workflow_templates.template_roots():
        files += [root, *root.glob("*.json")]
    return files


def _stamp(files):
    import hashlib

    digest = hashlib.sha256()
    for file in sorted(files):
        try:
            stat = file.stat()
        except OSError:
            continue
        digest.update(f"{file}|{stat.st_mtime_ns}|{stat.st_size}\n".encode())
    return digest.hexdigest()


def activate(folder, files=None):
    """Use unchanged answers kept in ``folder`` and report whether a warm cache was found."""
    file = Path(folder) / "startup-answers.json"
    try:
        stamp = _stamp(sources() if files is None else files)
        kept = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    except Exception as error:  # Only a cache: everything is worked out again.
        logging.debug("Startup answers were not read: %s", error)
        stamp, kept = None, {}
    answers = kept.get("answers") if isinstance(kept, dict) else None
    usable = stamp and isinstance(answers, dict) and kept.get("stamp") == stamp
    with _lock:
        _state.update(file=file if stamp else None, stamp=stamp, answers=answers if usable else {})
    return bool(usable and answers)


def save():
    from ruinedfooocus.core.config_io import save_json

    with _lock:
        _state["timer"] = None
        if _state["file"] is None:
            return
        file, data = _state["file"], {"stamp": _state["stamp"], "answers": dict(_state["answers"])}
    try:
        save_json(file, data)
    except (OSError, TypeError, ValueError) as error:  # A full drive, or no plain JSON.
        logging.debug("Startup answers were not saved: %s", error)


def _keep(key, value):
    with _lock:
        if len(_state["answers"]) >= LIMIT:
            _state["answers"].clear()
        _state["answers"][key] = value
        if _state["timer"] is None:
            _state["timer"] = timer = threading.Timer(SAVE_AFTER, save)
            timer.daemon = True
            timer.start()


def remembered(name):
    """For a function of plain values that returns plain JSON. An exception is not kept."""

    def wrap(function):
        @functools.wraps(function)
        def answer(*args):
            if _state["file"] is None:
                return function(*args)
            key = json.dumps([name, *args])
            if key in _state["answers"]:
                return _state["answers"][key]
            value = function(*args)
            _keep(key, value)
            return value

        return answer

    return wrap
