"""The backend's recent output for the Backend Console in a browser.

The desktop app reads the server's stdout itself; a browser cannot, so its console
stayed empty while the GPU was busy. The output still goes to the terminal; the last
lines are also kept here, numbered, for GET /api/v1/console.
"""

from collections import deque
import sys
import threading

MAX_LINES = 4000
_LOCK = threading.Lock()
_LINES = deque(maxlen=MAX_LINES)
_STATE = {"next": 0}


class _Tee:
    def __init__(self, stream):
        self._stream = stream
        self._partial = ""

    def write(self, text):
        written = self._stream.write(text)
        if isinstance(text, str) and text:
            with _LOCK:
                pending = self._partial + text
                *complete, self._partial = pending.split("\n")
                for line in complete:
                    # A progress bar redraws its line with \r: keep what was shown last.
                    line = line.rsplit("\r", 1)[-1].rstrip()
                    if line:
                        _LINES.append((_STATE["next"], line))
                        _STATE["next"] += 1
        return written

    def __getattr__(self, name):
        return getattr(self._stream, name)


def install():
    """Copy stdout and stderr into the buffer (once)."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is not None and not isinstance(stream, _Tee):
            setattr(sys, name, _Tee(stream))


def lines_after(after=-1, limit=1000):
    """Lines numbered above `after`, and the number to ask after next time."""
    with _LOCK:
        rows = [(number, line) for number, line in _LINES if number > after]
        last = _STATE["next"] - 1
    return {"lines": [line for _, line in rows[-limit:]], "last": last}
