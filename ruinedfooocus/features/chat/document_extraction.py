"""Prepare bounded document text outside compute; never install or resolve source paths."""

import base64
from concurrent.futures import CancelledError
import json
from pathlib import Path
import subprocess
import sys
import time

from ruinedfooocus.core.bounded_subprocess import run_bounded
from ruinedfooocus.core.paths import resource_path


DOCUMENT_SUFFIXES = (".pdf", ".docx")
MAX_DOCUMENT_BYTES = 64 * 1024 * 1024
MAX_DOCUMENT_TEXT = 4 * 1024 * 1024
MAX_PAGES = 1000
_MEMORY_LIMIT = 1024 * 1024 * 1024
# Small print stays readable for a model that sees: a schematic's 2 mm letters.
PAGE_SIDE = 2000
# One budget for waiting to be admitted, starting the child and parsing. Start-up is
# slow while a generation keeps the machine busy; page, size and memory limits bound
# the work itself.
_TIME_LIMIT = 60
_ERRORS = {
    "parser-unavailable": "The declared PDF parser is unavailable. Restart online without --skip-dependency-install to prepare application dependencies.",
    "encrypted-pdf": "This PDF asks for a password. Attach a copy without one.",
    "scanned-pdf": "This PDF has no text, only pictures. Choose a chat model that can see pictures.",
    "page-limit": "Attach a PDF with at most 1000 pages.",
    "pdf-limit": "This PDF exceeds the safe text-extraction limits.",
    "archive-limit": "This DOCX exceeds the safe XML or archive limits.",
    "text-limit": "This document has too much text: at most 4 MB.",
    "input-limit": "This document is too large: at most 64 MB.",
    "empty-docx": "This Word document has no text, only pictures or nothing. Attach the pictures instead.",
    "invalid-pdf": "This PDF is damaged or is not a real PDF. Save it again, then attach the new copy.",
    "invalid-docx": "This Word document is damaged or is not a real .docx file. Save it again as .docx, then attach the new copy.",
}


def _run_worker(kind, raw, *, max_output, deadline, check_cancelled=None):
    """The child's answer, or a ValueError that says what is wrong with the document."""
    contract = json.loads(resource_path("document_parsers.json").read_text(encoding="utf-8"))
    worker = str(Path(__file__).with_name("_document_worker.py"))
    try:
        output, _ = run_bounded(
            [sys.executable, "-I", worker, kind, contract["pdf"]["version"]],
            input_data=raw,
            timeout=_TIME_LIMIT,
            deadline=deadline,
            max_output=max_output,
            check_cancelled=check_cancelled,
            memory_limit=_MEMORY_LIMIT,
        )
        result = json.loads(output)
    except CancelledError:
        raise
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        raise ValueError(
            "Reading the document failed or took too long. Try again, or attach a shorter one."
        ) from error
    if isinstance(result, dict) and "error" in result:
        raise ValueError(_ERRORS.get(result["error"], "The document could not be read safely."))
    return result


def unlocked_pdf(raw, password=None):
    """A protected PDF without its password, b"" for one that needs none, None when it asks
    for a password and this one is missing or wrong. The password goes over the pipe only."""
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise ValueError(_ERRORS["input-limit"])
    try:
        result = _run_worker(
            ".pdf-unlock",
            json.dumps(password).encode("ascii") + b"\n" + raw,
            max_output=2 * MAX_DOCUMENT_BYTES,
            deadline=time.monotonic() + _TIME_LIMIT,
        )
    except ValueError as error:
        if str(error) == _ERRORS["encrypted-pdf"]:
            return None
        raise
    return base64.b64decode(result["data"])


def page_pictures(raw, numbers, words=(), *, small=False, check_cancelled=None):
    """{page number: [JPEG as base64, ...]} of a PDF's pages for a chat model that can see: the
    whole page, then a close-up of where ``words`` stand on it. In a ``small`` context a large
    close-up alone: two smaller pictures made models follow the wrong line."""
    wanted = {
        "numbers": [int(number) for number in numbers],
        "side": 0 if small else PAGE_SIDE,
        "close": 1900 if small else PAGE_SIDE,
        "alone": 1800 if small else 2400,
        "words": list(words),
    }
    result = _run_worker(
        ".pdf-pages",
        json.dumps(wanted).encode("utf-8") + b"\n" + raw,
        max_output=len(numbers) * 12 * 1024 * 1024 + 8192,
        deadline=time.monotonic() + _TIME_LIMIT,
        check_cancelled=check_cancelled,
    )
    pictures = result.get("pictures") if isinstance(result, dict) else None
    if not isinstance(pictures, list):
        raise ValueError("The document parser returned an invalid result.")
    return {
        int(number): [str(picture) for picture in shown if picture] for number, *shown in pictures
    }


def extract_document(raw, suffix):
    if (
        suffix not in DOCUMENT_SUFFIXES
        or not isinstance(raw, bytes)
        or len(raw) > MAX_DOCUMENT_BYTES
    ):
        raise ValueError(_ERRORS["input-limit"])
    from ruinedfooocus.app.preparation_admission import preparation_admission

    deadline = time.monotonic() + _TIME_LIMIT

    def prepare():
        result = _run_worker(
            suffix,
            raw,
            max_output=2 * MAX_DOCUMENT_TEXT + 1024 * 1024,
            deadline=deadline,
        )
        if not isinstance(result, dict) or set(result) != {"text", "pages"}:
            raise ValueError("The document parser returned an invalid result.")
        text, pages = result["text"], result["pages"]
        if (
            not isinstance(text, str)
            or len(text.encode("utf-8")) > MAX_DOCUMENT_TEXT
            or not isinstance(pages, list)
            or len(pages) > MAX_PAGES
        ):
            raise ValueError("The document parser returned an invalid result.")
        previous = 0
        for start, end, page in pages:
            if (
                any(type(value) is not int for value in (start, end, page))
                or not previous < start <= end <= text.count("\n") + 1
                or not 1 <= page <= MAX_PAGES
            ):
                raise ValueError("The document parser returned invalid page references.")
            previous = end
        return text, tuple(tuple(location) for location in pages)

    return preparation_admission.submit_work(prepare).result()
