"""Beside a game RF uses only part of the graphics card.

A lower rank does not help a game enough: work that has begun is not interrupted, and a
picture drawn at full speed took a game from 51 to 31 frames a second. So RF works for a
few milliseconds, waits until the card has finished, and pauses, layer by layer. The
picture takes about twice as long; without a game nothing changes.
"""

import os
import time

SHARE = 0.5
# Work this long between two pauses: well under one frame of a game at 60 frames a second.
BURST_SECONDS = 0.006
LONGEST_PAUSE = 0.25


def wanted_share():
    """RF's part of the card's time beside a game; RF_GAME_SHARE=1 turns pausing off."""
    try:
        share = float(os.environ.get("RF_GAME_SHARE", ""))
    except ValueError:
        return SHARE
    return min(1.0, max(0.1, share)) if share == share else SHARE


class Pace:
    """Called after each layer; ``wait`` returns when the card has done what it was given."""

    def __init__(self, wait, game, share=SHARE, clock=time.perf_counter, sleep=time.sleep):
        self.wait, self.game, self.share = wait, game, share
        self.clock, self.sleep = clock, sleep
        self.since = None
        # Layers per turn: many small ones or a single large one, whatever fills it.
        self.layers, self.done = 1, 0

    def __call__(self, module=None, args=None, output=None):
        if not self.game():
            self.since, self.layers, self.done = None, 1, 0
            return
        weight = getattr(module, "weight", None)
        if module is not None and getattr(weight, "ndim", 0) < 2:
            return  # Norms and activations are over at once.
        self.done += 1
        if self.done < self.layers:
            return  # Waiting after every small layer would cost more than the layers.
        self.wait()
        now, layers, self.done = self.clock(), self.done, 0
        if self.since is None:
            self.since = now
            return
        worked = max(now - self.since, 1e-6)
        # At most twice as many as last time: the next layers may be larger ones.
        self.layers = max(1, min(layers * 2, round(layers * BURST_SECONDS / worked)))
        self.sleep(min(LONGEST_PAUSE, worked * (1 / self.share - 1)))
        self.since = self.clock()


def _wait_for_card():
    import torch

    # A blocking event sleeps; synchronize() would keep a processor thread spinning.
    event = torch.cuda.Event(blocking=True)
    event.record()
    event.synchronize()


def start():
    """Pace this run while a game is there. Returns what ends it (``remove``), or None."""
    import torch

    from ruinedfooocus.app import game_watch

    share = wanted_share()
    if share >= 1 or not game_watch.WATCHES or not torch.cuda.is_available():
        return None
    from torch.nn.modules.module import register_module_forward_hook

    return register_module_forward_hook(Pace(_wait_for_card, game_watch.running, share))
