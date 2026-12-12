"""Keep slow events from covering groups of controls with Gradio's full overlay.

Gradio's default ``show_progress="full"`` draws a dark "processing" overlay on
every output of an event until it finishes. An event that updates many controls,
or one that runs while the user types or selects, then makes that whole part of
the page look frozen. This policy switches such events to the minimal indicator.
Events that chose their own progress mode or a ``show_progress_on`` spot are left
alone; nothing in the app asks for "full" explicitly.
"""

# Events that fire while the user works; any overlay over several controls blinks.
FREQUENT = frozenset({"input", "change", "select", "expand", "collapse", "focus", "blur"})
MANY_OUTPUTS = 4


def blocking(block_fn):
    """Whether this event would cover several controls with the full overlay."""
    if block_fn.fn is None or block_fn.show_progress != "full" or block_fn.show_progress_on:
        return False
    outputs = len(block_fn.outputs)
    frequent = any(event in FREQUENT for _, event in block_fn.targets)
    return outputs >= MANY_OUTPUTS or (frequent and outputs >= 2)


def apply(root):
    """Switch blocking events to the minimal indicator; the browser reads the new config."""
    changed = 0
    for block_fn in root.fns.values():
        if blocking(block_fn):
            block_fn.show_progress = "minimal"
            changed += 1
    if changed:
        root.config = root.get_config_file()
    return changed
