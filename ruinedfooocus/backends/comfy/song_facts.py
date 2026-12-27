"""Tempo, key and metre of a song: what a description states, and the plan a model writes.

ACE-Step 1.5 and ACE Music write a small YAML plan before the music. A value the user states
is put into it as it is; the model writes the others."""

import re

import yaml

ROOTS = "C C# Db D D# Eb E F F# Gb G G# Ab A A# Bb B".split()
KEYS = [f"{root} {scale}" for scale in ("major", "minor") for root in ROOTS]
METRES = {"2/4": 2, "3/4": 3, "4/4": 4, "6/8": 6}

_BPM = re.compile(
    r"(?<![\d.])(\d{2,3})(?:\s*(?:-|–|to)\s*(\d{2,3}))?\s*(?:bpm|beats per minute)\b"
    r"|\b(?:bpm|tempo)\s*[:=]?\s*(\d{2,3})(?![\d.])",
    re.I,
)
# "A minor" is a key, "a minor change" is not: a capital, and a place a key stands in.
_KEY = re.compile(
    r"(?:(?P<before>\b(?:in|key(?: of)?|key\s*:)\s+))?"
    r"(?<![A-Za-z#♯♭])(?P<root>[A-G])(?P<sign>\s?[#♯♭]|b|[\s-](?:sharp|flat))?\s+"
    r"(?P<scale>[Mm]ajor|[Mm]inor)\b(?P<after>\s*(?:$|[,.;:)\]\n/|]|key\b|scale\b))?"
)
_METRE = re.compile(r"(?<![\d/])(2/4|3/4|4/4|6/8)(?![\d/])")


def stated(text):
    """{"bpm", "keyscale", "timesignature"}: those a description names, and only once."""
    text = str(text or "")
    found = {}
    tempos = set()
    for low, high, named in _BPM.findall(text):
        tempos.add(round((int(low) + int(high)) / 2) if high else int(low or named))
    if len(tempos) == 1 and 30 <= (tempo := tempos.pop()) <= 300:
        found["bpm"] = tempo
    keys = set()
    for match in _KEY.finditer(text):
        if match["before"] is None and match["after"] is None:
            continue
        sign = (match["sign"] or "").strip(" -").lower()
        sign = {"sharp": "#", "♯": "#", "flat": "b", "♭": "b"}.get(sign, sign)
        key = f"{match['root']}{sign} {match['scale'].lower()}"
        if key in KEYS:
            keys.add(key)
    if len(keys) == 1:
        found["keyscale"] = keys.pop()
    metres = set(_METRE.findall(text))
    if len(metres) == 1:
        found["timesignature"] = METRES[metres.pop()]
    return found


# Letters only one of the languages has that the models sing.
_LETTERS = (
    ("uk", "\u0456\u0457\u0454\u0491"),
    ("ru", "\u044b\u044d\u0451"),
    ("sr", "\u0452\u0458\u0459\u045a\u045b\u045f"),
    ("ja", "\u3041-\u30fa"),
    ("ko", "\uac00-\ud7a3"),
    ("el", "\u03b1-\u03c9"),
    ("he", "\u05d0-\u05ea"),
    ("th", "\u0e01-\u0e2e"),
    ("hi", "\u0905-\u0939"),
)


def language_of(lyrics):
    """The language of lyrics whose letters tell it, or None: the model finds the others."""
    words = re.sub(r"\[[^\]\n]*\]", " ", str(lyrics or "")).lower()
    found = {code for code, letters in _LETTERS if re.search(f"[{letters}]", words)}
    return found.pop() if len(found) == 1 else None


def _whole(value, low, high):
    return type(value) is int and low <= value <= high


# The plan's fields in the order both models write them, and what each may hold.
FIELDS = {
    "bpm": lambda value: _whole(value, 30, 300),
    "caption": lambda value: isinstance(value, str) and len(value.split()) > 2,
    "duration": lambda value: _whole(value, 10, 600),
    "keyscale": lambda value: (
        isinstance(value, str) and re.fullmatch(r"[A-G][#b♯♭]? (major|minor)", value) is not None
    ),
    "language": lambda value: (
        isinstance(value, str) and re.fullmatch(r"[a-z]{2,3}|unknown", value) is not None
    ),
    "timesignature": lambda value: _whole(value, 2, 12),
}


def line(key, value):
    return yaml.safe_dump({key: value}, allow_unicode=True, width=float("inf"))


def read(text, given):
    """(values, the text they stand in, the field to write next) of a plan so far.

    Reading stops at the first field that is missing, not allowed or not as given."""
    starts = list(re.finditer(rf"(?m)^({'|'.join(FIELDS)}):", text))
    values, end = {}, 0
    for place, (key, allowed) in enumerate(FIELDS.items()):
        if place >= len(starts) or starts[place][1] != key or starts[place].start() != end:
            return values, text[:end], key
        stop = starts[place + 1].start() if place + 1 < len(starts) else len(text)
        body = text[starts[place].end() : stop]
        if not body.endswith("\n"):
            return values, text[:end], key
        try:
            value = yaml.safe_load(text[end:stop])[key]
        except yaml.YAMLError:  # A caption may hold a colon the model did not quote.
            value = " ".join(body.split())
        if key == "language" and value is False:  # YAML reads Norwegian's "no" so.
            value = "no"
        if key == "caption" and isinstance(value, str):
            value = " ".join(value.split())
        if value != given[key] if key in given else not allowed(value):
            return values, text[:end], key
        values[key] = value
        end = stop
    return values, text[:end], None


def written(write, given, caption="", tries=8):
    """(values, text) of a whole plan: ``write(text so far, number of the try)`` continues it.
    None when the model gives no usable one. ``caption``: the user's description, for a model
    that writes none of its own."""
    text = ""
    for number in range(tries + len(given)):
        values, text, key = read(text, given)
        while key in given:
            values, text, key = read(text + line(key, given[key]), given)
        if key is None:
            return values, text
        more = write(text, number)
        if key == "caption" and caption and not re.match(r"\s*caption:", more):
            given = {**given, "caption": " ".join(caption.split())}
            more = line("caption", given["caption"]) + more.lstrip()
        text += more.rstrip("\n") + "\n"
    values, _, key = read(text, given)
    return (values, text) if key is None else None


def stuck(codes):
    """Whether music codes at 5 a second stopped moving on: 20 seconds of a few codes, or 30
    seconds that repeat an earlier passage code by code. A chorus sung again shares at most
    about half of its codes with the first, so repetition in the music passes."""
    import numpy as np

    codes = np.asarray(codes)
    for end in range(100, len(codes) + 1, 25):
        if len(np.unique(codes[end - 100 : end])) < 40:
            return True
    for end in range(175, len(codes) + 1, 25):
        start = end - 150
        part = codes[start:end]
        if any(
            (part == codes[start - lag : end - lag]).mean() >= 0.8 for lag in range(1, start + 1)
        ):
            return True
    return False
