"""A chat model that Windows moved off the graphics card.

When other programs fill the card, Windows keeps part of the model in system memory and
leaves it there after they let go: Gemma 4 26B then wrote 31 tokens a second instead of 91,
and the desktop stuttered. Only loading it again brings it back. The same goes for layers RF
left on the processor because the card was busy while the model loaded.
"""

import sys
import time

GB = 1024**3
# What a healthy model keeps there anyway: 0.0 to 0.3 GB for Gemma 4 26B.
USUAL = 0.4 * GB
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


def missing_bytes(shared, on_purpose=0):
    """How much of the model is not on the card. ``on_purpose``: what RF kept on the
    processor (--n-cpu-moe); the driver counts that memory as shared too, so the two are
    never added up."""
    return max(0, on_purpose or 0, (shared or 0) - USUAL)


def should_reload(model, missing, free, margin=0.75 * GB, now=None):
    """Whether loading ``model`` again would bring it back: enough of it is missing, the card
    has room for that now, and it was not tried a moment ago."""
    if missing < LEAST or free is None or free < missing + margin:
        return False
    now = time.monotonic() if now is None else now
    if now - _tried.get(model, -PAUSE) < PAUSE:
        return False
    _tried[model] = now
    return True


def check(client, model):
    """should_reload for a running llama-server, measured now; False when in doubt."""
    # Chat's requests go through a wrapper; the server itself knows its process.
    client = getattr(client, "client", None) or client
    process = getattr(client, "process", None)
    missing = missing_bytes(
        shared_bytes(getattr(process, "pid", None)), getattr(client, "cpu_expert_bytes", 0)
    )
    if missing < LEAST:
        return False
    from ruinedfooocus.app import resource_monitor

    vram = resource_monitor.sample().get("vram") or {}
    if vram.get("shared"):  # An integrated GPU works in system memory anyway.
        return False
    from ruinedfooocus.app import game_watch

    free = vram.get("free")
    if free is not None:
        free = max(0, free - game_watch.room(vram.get("total")))
    again = should_reload(str(model), missing, free)
    room = "unknown" if free is None else f"{free / GB:.1f} GB"
    print(
        f"[Chat] {missing / GB:.1f} GB of the chat model is not on the graphics card, {room} is "
        f"free there: {'loading it once more' if again else 'it stays as it is'}."
    )
    return again
