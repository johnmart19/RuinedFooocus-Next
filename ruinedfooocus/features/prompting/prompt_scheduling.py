"""Resolve explicit prompt schedules without changing ordinary bracketed text."""

import math
import random
import re


_BRACKETS = re.compile(r"\\.|\[(?P<body>(?:\\.|[^\[\]\\])*)\]")


def _split(text, delimiter):
    """Split at top-level delimiters; a weight such as (red:1.3) or <lora:a:1> stays whole."""
    parts = []
    start = index = depth = 0
    while index < len(text):
        if text[index] == "\\" and index + 1 < len(text) and text[index + 1] in "\\[]:~^/?|()":
            index += 2
            continue
        if text[index] == "(" or (text[index] == "<" and ">" in text[index:]):
            depth += 1
        elif text[index] in ")>" and depth:
            depth -= 1
        if text[index] == delimiter and not depth:
            parts.append(text[start:index])
            start = index + 1
        index += 1
    return parts + [text[start:]]


def _scheduled_text(body, step, steps):
    def boundary(value):
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError(value)
        return int(number * steps) if number < 1 else int(number)

    parts = _split(body, ":")
    if len(parts) > 1:
        try:
            if len(parts) == 4 and parts[2] == "":
                body = parts[0] if boundary(parts[1]) <= step < boundary(parts[3]) else ""
            elif len(parts) == 3:
                body = parts[0] if step < boundary(parts[2]) else parts[1]
            elif len(parts) == 2:
                body = parts[0] if step >= boundary(parts[1]) else ""
            else:
                return None
        except ValueError:
            return None
        # A schedule's selected side may itself alternate: [red|blue:green:0.5].
        selected = _scheduled_text(body, step, steps)
        return body if selected is None else selected

    for operator in "~^/\\?|":
        options = _split(body, operator)
        if len(options) == 1:
            continue
        if operator != "|" and not all(options):
            return None
        if operator == "~":
            index = step // max(round(steps / 10), 2)
        elif operator == "?":
            index = random.randrange(len(options))
        elif operator == "|":
            index = step
        else:
            index = round(step + (steps - step) * step / steps)
            if operator in ("^", "\\") and step > steps / 2:
                options.reverse()
            if operator == "/" and step > steps / 2:
                return options[-1]
            if operator == "\\" and step < steps / 2:
                return options[0]
        return options[index % len(options)]
    return None
