"""Prompt words that change while the picture is made, in the AUTOMATIC1111 way.

[from:to:0.5]  "from" for the first half of the steps, then "to"
[to:0.5]       adds "to" after half of the steps
[from::0.5]    removes "from" after half of the steps

A number of 1 or more counts steps instead.
"""

import re

_SCHEDULE = re.compile(r"\[(?:([^\[\]:]*):)?([^\[\]:]*):\s*(\d+(?:\.\d+)?|\.\d+)\s*\]")


def scheduled(text) -> bool:
    """A structured (JSON) prompt keeps its brackets."""
    return (
        isinstance(text, str)
        and not text.lstrip().startswith("{")
        and _SCHEDULE.search(text) is not None
    )


def segments(text, steps):
    """``[(start, end, words)]`` over 0..1 of the steps, in order and without gaps."""

    def moment(value):
        number = float(value)
        return min(number if number < 1 else number / max(int(steps or 1), 1), 1.0)

    def at(position):
        def choose(match):
            before, after, when = match.groups()
            return (before or "") if position < moment(when) else after

        previous, words = None, text
        while words != previous:  # A chosen side may hold a schedule itself.
            previous, words = words, _SCHEDULE.sub(choose, words)
        return re.sub(r"\s{2,}", " ", re.sub(r"\s+,", ",", words)).strip(" ,")

    edges, previous, words = {0.0, 1.0}, None, text
    while words != previous:
        previous = words
        edges.update(moment(match.group(3)) for match in _SCHEDULE.finditer(words))
        words = _SCHEDULE.sub(lambda match: f"{match.group(1) or ''} {match.group(2)}", words)
    edges = sorted(edges)
    result = []
    for start, end in zip(edges, edges[1:], strict=False):
        words = at((start + end) / 2)
        if result and result[-1][2] == words:
            result[-1] = (result[-1][0], end, words)
        else:
            result.append((start, end, words))
    return result
