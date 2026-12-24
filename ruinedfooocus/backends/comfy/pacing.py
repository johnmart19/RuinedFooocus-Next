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
# Loading a model is not drawing: a pause as long as it made the first step take 54 s.
LONGEST_PAUSE = 0.05


def wanted_share():
    """RF's part of the card's time beside a game; RF_GAME_SHARE=1 turns pausing off."""
    try:
        share = float(os.environ.get("RF_GAME_SHARE", ""))
    except ValueError:
        return SHARE
    return min(1.0, max(0.1, share)) if share == share else SHARE


class Card:
    """Times RF's own work with the card's clock. A clock here also counted the waiting
    while the game drew: turns shrank, pauses grew, and a step took ten times as long."""

    def recording(self):
        """Whether ComfyUI records the work for a graph now (music and text models): a wait
        inside a recording breaks it, and the job failed."""
        import torch

        return torch.cuda.is_current_stream_capturing()

    def mark(self):
        import torch

        # Blocking: the thread sleeps while it waits instead of keeping the processor busy.
        event = torch.cuda.Event(enable_timing=True, blocking=True)
        event.record()
        return event

    def finish(self, begun):
        """Wait for everything since ``begun``; the seconds the card took for it."""
        end = self.mark()
        end.synchronize()
        try:
            return begun.elapsed_time(end) / 1000
        except RuntimeError:  # A driver without timers: turns of a fixed number of layers.
            return BURST_SECONDS


class Pace:
    """Called after each layer: ends RF's turn on the card when it has lasted long enough."""

    def __init__(self, card, game, share=SHARE, sleep=time.sleep):
        self.card, self.game, self.share, self.sleep = card, game, share, sleep
        # Layers per turn: many small ones or a single large one, whatever fills it.
        self.begun, self.layers, self.done = None, 1, 0

    def __call__(self, module=None, args=None, output=None):
        if not self.game():
            self.begun, self.layers, self.done = None, 1, 0
            return
        weight = getattr(module, "weight", None)
        if module is not None and getattr(weight, "ndim", 0) < 2:
            return  # Norms and activations are over at once.
        self.done += 1
        if self.done < self.layers:
            return  # Waiting after every small layer would cost more than the layers.
        if self.card.recording():
            self.begun, self.done = None, 0
            return
        layers, self.done = self.done, 0
        if self.begun is not None:
            worked = max(self.card.finish(self.begun), 1e-6)
            # At most twice as many as last time: the next layers may be larger ones.
            self.layers = max(1, min(layers * 2, round(layers * BURST_SECONDS / worked)))
            self.sleep(min(LONGEST_PAUSE, worked * (1 / self.share - 1)))
        self.begun = self.card.mark()


def start():
    """Pace this run while a game is there. Returns what ends it (``remove``), or None."""
    import torch

    from ruinedfooocus.app import game_watch

    share = wanted_share()
    if share >= 1 or not game_watch.WATCHES or not torch.cuda.is_available():
        return None
    from torch.nn.modules.module import register_module_forward_hook

    return register_module_forward_hook(Pace(Card(), game_watch.running, share))
