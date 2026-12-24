"""``--debug``: everything RF, ComfyUI and PyTorch report, in one file to look into.

The console stays as it is. Left out are the parts that would write down addresses with
keys (the download libraries); anything that still looks like a key is blacked out.
"""

import faulthandler
import logging
import re
import sys
import threading
import time
import warnings
from pathlib import Path

KEPT = 5
# They log whole addresses and headers.
QUIET = (
    "urllib3",
    "requests",
    "httpx",
    "httpx2",
    "httpcore",
    "httpcore2",
    "huggingface_hub",
    "filelock",
    "multipart",
    "python_multipart",
    "websockets",
    "asyncio",
    "PIL",
    "numba",
    "matplotlib",
)
_SECRET = re.compile(
    r"(?i)((?:token|api[_-]?key|key|password|secret|signature|authorization)[\"']?\s*[=:]\s*[\"']?"
    r"(?:bearer\s+)?)[^\s\"'&,}]+|\bbearer\s+\S+|\bhf_[A-Za-z0-9]{8,}"
)


def without_secrets(text: str) -> str:
    return _SECRET.sub(lambda found: (found[1] or "") + "***", text)


class _Format(logging.Formatter):
    def format(self, record):
        return without_secrets(super().format(record))


def start(folder) -> Path:
    """Write every log line to a new file in ``folder`` (the newest ones are kept)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in sorted(folder.glob("debug-*.log"))[: -(KEPT - 1) or None]:
        try:
            old.unlink()
        except OSError:  # Open in another RF.
            pass
    path = folder / f"debug-{time.strftime('%Y-%m-%d_%H-%M-%S')}.log"
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig()
    for handler in root.handlers:
        if handler.level < root.level:
            handler.setLevel(root.level)  # The console shows what it did before.
    record = logging.FileHandler(path, encoding="utf-8")
    record.setFormatter(_Format("%(asctime)s %(levelname)s %(name)s [%(threadName)s] %(message)s"))
    root.addHandler(record)
    root.setLevel(logging.DEBUG)
    for name in QUIET:
        logging.getLogger(name).setLevel(logging.WARNING)
    warnings.simplefilter("default")
    logging.captureWarnings(True)
    faulthandler.enable(record.stream)

    def crashed(details):
        logging.error(
            "Thread %s ended with an error",
            getattr(details.thread, "name", "?"),
            exc_info=(details.exc_type, details.exc_value, details.exc_traceback),
        )

    threading.excepthook = crashed
    logging.info("Python %s", sys.version)
    return path
