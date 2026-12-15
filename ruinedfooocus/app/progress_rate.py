"""Speed and time left for a running sampler or a model writing text.

The worker reports these with each step ("12/30 · 2.41 it/s · ETA 0:05"); a magic
prompt reports tokens per second. Counting restarts when the count goes back
(a new image, a Hires fix pass, a second sampler in the workflow).
"""

import time


class Rate:
    def __init__(self):
        self.start = None
        self.first = 0
        self.last = None

    def update(self, done, total=None, now=None):
        """(per second, seconds left) after `done` of `total`; None until measurable."""
        now = time.monotonic() if now is None else now
        if self.start is None or self.last is None or done < self.last:
            self.start, self.first = now, done
        self.last = done
        elapsed, counted = now - self.start, done - self.first
        if elapsed <= 0 or counted <= 0:
            return None, None
        rate = counted / elapsed
        left = max(0.0, (total - done) / rate) if total else None
        return rate, left


def clock(seconds):
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def describe(rate, left, unit="it"):
    """'2.41 it/s · ETA 0:05', or '3.20 s/it' when a step takes longer than a second."""
    parts = []
    if rate:
        parts.append(f"{rate:.2f} {unit}/s" if rate >= 1 else f"{1 / rate:.2f} s/{unit}")
    if left is not None:
        parts.append(f"ETA {clock(left)}")
    return " · ".join(parts)
