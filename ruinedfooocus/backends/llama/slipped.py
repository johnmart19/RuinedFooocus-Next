"""A chat model that Windows moved off the graphics card.

When other programs fill the card, Windows keeps part of the model in system memory and
leaves it there after they let go: Gemma 4 26B then wrote 31 tokens a second instead of 91,
and the desktop stuttered. Only loading it again brings it back. The same goes for layers RF
left on the processor because the card was busy while the model loaded.
"""

import sys
import time

GB = 1024**3
# What a healthy model keeps there anyway (its word table, transfer buffers).
USUAL = 1.2 * GB
LEAST = 1.0 * GB
# Loading again costs up to half a minute: not again at once when it did not help.
PAUSE = 600.0
_tried: dict[str, float] = {}


def shared_bytes(pid, items=None):
    """The system memory the driver counts for this process, or None when unknown."""
    if sys.platform != "win32" or not pid:
        return None
    from ruinedfooocus.backends.comfy import vram_budget

    try:
        if items is None:
            items = vram_budget._counter_items(vram_budget.SHARED_COUNTER)
    except (OSError, AttributeError, ValueError):
        return None
    if items is None:
        return None
    return sum(
        value
        for name, value in items
        if (match := vram_budget._INSTANCE.search(name or "")) and int(match.group(1)) == pid
    )


def slipped_bytes(shared, on_purpose=0):
    """How much of the model is off the card that should be on it. ``on_purpose``: what RF
    keeps in RAM itself (--n-cpu-moe)."""
    gone = (shared or 0) - on_purpose - USUAL
    return gone if gone >= LEAST else 0


def should_reload(model, shared, free, on_purpose=0, margin=1.5 * GB, now=None):
    """Whether loading ``model`` again would bring it back: enough of it is gone, or RF kept
    layers on the processor for want of room, the card has room for that now, and it was not
    tried a moment ago."""
    gone = slipped_bytes(shared, on_purpose) + on_purpose
    if gone < LEAST or free is None or free < gone + margin:
        return False
    now = time.monotonic() if now is None else now
    if now - _tried.get(model, -PAUSE) < PAUSE:
        return False
    _tried[model] = now
    return True


def check(client, model):
    """should_reload for a running llama-server, measured now; False when in doubt."""
    process = getattr(client, "process", None)
    shared = shared_bytes(getattr(process, "pid", None))
    on_purpose = getattr(client, "cpu_expert_bytes", 0) or 0
    gone = slipped_bytes(shared, on_purpose) + on_purpose
    if gone < LEAST:
        return False
    from ruinedfooocus.app import resource_monitor

    vram = resource_monitor.sample().get("vram") or {}
    if vram.get("shared"):  # An integrated GPU works in system memory anyway.
        return False
    if not should_reload(str(model), shared, vram.get("free"), on_purpose):
        return False
    print(
        f"[Chat] {gone / GB:.1f} GB of the chat model is not on the graphics card and there is "
        "room again: loading it once more."
    )
    return True
