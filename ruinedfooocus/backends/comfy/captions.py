"""The captions Ideogram's language model wrote, kept while RF runs.

ComfyUI forgets a result as soon as another workflow runs: one picture with another model in
between, and the same prompt's caption was written again, for 26-45 seconds. It is a page of
text that depends on the prompt, the picture's shape and the settings alone."""

from collections import OrderedDict
import json
import math

NODE = "Ideogram46MagicPrompt"
KEPT = 64
_written: OrderedDict = OrderedDict()
# The model files of the workflow that runs now: another writer gives another caption.
_writer = {"files": ""}


def writer(prompt):
    """Note which files ``prompt`` writes its captions with: every loader before the node."""
    found, seen = [], set()
    ahead = [key for key, node in prompt.items() if node.get("class_type") == NODE]
    while ahead:
        key = ahead.pop()
        if key in seen:
            continue
        seen.add(key)
        node = prompt.get(key) or {}
        for name, value in (node.get("inputs") or {}).items():
            if isinstance(value, list) and len(value) == 2:
                ahead.append(str(value[0]))
            elif node.get("class_type") != NODE and name != "value":
                found.append((str(node.get("class_type")), name, value))
    _writer["files"] = json.dumps(sorted(found, key=str), default=str)


def remember(execute):
    """``execute`` of the node, run only for a caption that is not written yet."""

    def run(cls, clip, prompt, seed, width=None, height=None, images=None, **settings):
        # With pictures to edit, what they show decides too.
        if any(batch is not None for batch in (images or {}).values()):
            return execute(cls, clip, prompt, seed, width, height, images=images, **settings)
        unit = math.gcd(width, height) if width and height else 0
        shape = (width // unit, height // unit) if unit else None
        key = (_writer["files"], prompt, seed, shape, tuple(sorted(settings.items())))
        if key in _written:
            _written.move_to_end(key)
            return _written[key]
        result = execute(cls, clip, prompt, seed, width, height, images=images, **settings)
        _written[key] = result
        while len(_written) > KEPT:
            _written.popitem(last=False)
        return result

    run._rf_remembers = True
    return run


def install(nodes):
    """Once ComfyUI's nodes are loaded (``nodes``: its class mappings)."""
    node = nodes.get(NODE)
    execute = getattr(node, "__dict__", {}).get("execute")
    if not isinstance(execute, classmethod):  # A later ComfyUI may build it differently.
        return False
    if not getattr(execute.__func__, "_rf_remembers", False):
        node.execute = classmethod(remember(execute.__func__))
    return True
