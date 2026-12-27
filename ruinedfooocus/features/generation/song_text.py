"""The words of a song and the controls every music workflow shares.

Lyrics are sung as they are written. Notes such as "(20 s instrumental - bass + cowbell)" or
"[Hook 2 - darker, wider imagery]" are found here, so the page can offer to move them to the
description; nothing is removed unasked."""

import re

# The name of a part at the start of a tag. The first match wins.
_SECTIONS = (
    (r"pre[\s-]?(chorus|hook)", "Pre-Chorus"),
    (r"post[\s-]?(chorus|hook)", "Post-Chorus"),
    (r"intro", "Intro"),
    (r"outro|ending", "Outro"),
    (r"bridge|build|breakdown", "Bridge"),
    (r"instrumental|break\b|interlude", "Instrumental"),
    (r"solo", "Solo"),
    (r"chorus|hook|refrain|drop|anthem|chant", "Chorus"),
    (r"verse|strophe|rap", "Verse"),
)
_TAG = re.compile(r"\[([^\[\]\n]+)\]")
_ASIDE = re.compile(r"[(（]([^()（）\n]+)[)）]")
_PLAYS = re.compile(
    r"instrumental|\bsolo\b|\bdrops?\b|\bbeats?\b|synth|drums?\b|\bbass\b|\b808s?\b|guitar|hi-hats",
    re.I,
)
# "(Voice: radio filter)", "(whispered, panning)": how, not what.
_MANNER = re.compile(r"^\s*(?:sound|voice|vocals?|whispered|spoken|shouted|aggressive)\b", re.I)
_NOTE_AFTER = re.compile(r"\s*(?:[:|]|\s[-–—])\s*(.*)$")


def section(name):
    """A tag's plain name ("Hook 2 - darker" is a chorus), or None: a direction such as
    "Build-up with snare rolls" is longer than the name of a part."""
    head = re.split(r"\s*[/:,(]\s*|\s+[-–—]\s+", name.strip())[0]
    if len(head.split()) > 3:
        return None
    for words, plain in _SECTIONS:
        if re.search(rf"\b(?:{words})", head, re.I):
            return plain
    return None


def _tag_note(name):
    """What a tag says beyond the name of its part, or ""."""
    if section(name):
        found = _NOTE_AFTER.search(name)
        return found[1].strip() if found else ""
    plays = _PLAYS.search(name) or _MANNER.match(name) or len(name.split()) > 2
    return name.strip() if plays else ""


def _aside_note(words):
    """An aside on how something is played; a sung echo "(I'm just a ghost)" is none."""
    return words.strip() if _PLAYS.search(words) or _MANNER.match(words) else ""


def directions(text, tags=True):
    """The playing notes in lyrics. ``tags`` False: a model that reads notes in its tags."""
    text = str(text or "")
    found = [_tag_note(name) for name in _TAG.findall(text)] if tags else []
    found += [_aside_note(words) for words in _ASIDE.findall(text)]
    return list(dict.fromkeys(note for note in found if note))


def without_directions(text, tags=True):
    """The lyrics without those notes; every other character stays."""

    def plain(match):
        name = match[1]
        if not (note := _tag_note(name)):
            return match[0]
        return f"[{name[: name.rindex(note)].rstrip(' :|-–—')}]" if section(name) else ""

    lines = []
    for line in str(text or "").splitlines():
        kept = _TAG.sub(plain, line) if tags else line
        kept = _ASIDE.sub(lambda match: "" if _aside_note(match[1]) else match[0], kept)
        if kept == line:
            lines.append(line)
        elif kept.strip():
            lines.append(re.sub(r"[ \t]{2,}", " ", kept).strip())
        elif re.search("instrumental|solo", line, re.I):  # A part without words stays one.
            lines.append("[Instrumental]")
    return "\n".join(lines).strip()


# A song of this length fits most lyrics; the models that write one end it with its words.
LENGTH = 240
LENGTH_HINT = "The longest it may get, in seconds; a song may end earlier."
PLANNED_HINT = "In seconds; Auto fits the length to the words."
PLAN_SWITCH = "Plan the melody first"
MELODY_PLANS = {"full": "Melody and chords", "melody": "Melody only"}
# Facts the models plan themselves when nobody states them: {input: (label, help)}.
_STATED = "Auto: from your description, or the model chooses."
FACTS = {
    "bpm": ("Tempo (BPM)", _STATED),
    "keyscale": ("Key", _STATED),
    "timesignature": ("Time signature", _STATED),
    "language": ("Language", "Auto: found from the lyrics."),
}
LYRICS_HINT = (
    "The words to sing, or nothing for an instrumental. "
    "Put [Verse], [Chorus], [Bridge] or [Instrumental] on a line of its own."
)


def _parts(options):
    """(the option for the words, the one for the length) of a workflow that sings, or None."""
    words = next((one for one in options if str(one.get("label")).lower() == "lyrics"), None)
    if words is None:
        return None
    length = next(
        (
            one
            for one in options
            if re.search("duration|song length", str(one.get("label")), re.I)
            and one.get("kind") in ("FLOAT", "INT")
            and not one.get("advanced")
        ),
        None,
    )
    return words, length


def _planned(options):
    """Whether the workflow's model writes tempo, key and length into a plan of its own."""
    names = {option["name"].rpartition(".")[2] for option in options}
    return {"bpm", "keyscale"} <= names


def plain_options(options, template_id=""):
    """The same two controls for every model that sings: empty lyrics instead of the author's
    sample song, and a length under one name that starts at a whole song. A model that plans
    its songs gets "Auto" for the length, tempo and key."""
    for option in list(options):
        if option.get("label") == "Mode" and "melody" in (option.get("choices") or []):
            option.update(label="Melody plan", choice_labels=MELODY_PLANS)
            switch = next((one for one in options if one["label"] == PLAN_SWITCH), None)
            if switch:  # The kind of plan matters only where one is made.
                option["requires_all"] = [{"key": switch["name"], "value": True}]
                options.remove(switch)
                options.insert(options.index(option), switch)
                break
    if found := _parts(options):
        words, length = found
        words.update(label="Lyrics", default="", info=LYRICS_HINT, multiline=True)
        planned = _planned(options)
        if planned and length is None:
            length = next(one for one in options if one["name"].endswith(".song_seconds"))
        if planned:
            length.update(
                label="Song length", default=None, info=PLANNED_HINT, min=1, max=600, step=1,
                advanced=False,
            )  # fmt: skip
            for option in options:
                if fact := FACTS.get(option["name"].rpartition(".")[2]):
                    option.update(label=fact[0], info=fact[1], default=None, advanced=False)
                    if option.get("choices"):
                        option["choices"] = [one for one in option["choices"] if one != "Automatic"]
                    else:
                        option["min"] = 30
            # What people set first, in this order.
            first = [words, length] + [
                option
                for fact in FACTS
                for option in options
                if option["name"].endswith(f".{fact}")
            ]
            options[:] = first + [one for one in options if one not in first]
        elif length is not None:
            # The Flash template promotes an unconstrained integer, but its encoder
            # accepts at most 600 seconds. Preserve the native limits of other nodes.
            longest = length.get("max") or 600
            if longest > 86400:
                longest = 600
            preferred = {
                "rf_audio_yue2_ftw_text2music": 480,
                "audio_yue2_music_cover": 360,
                "audio_yue2_text2music": 360,
            }.get(template_id, LENGTH)
            length.update(
                label="Song length",
                default=min(preferred, longest),
                info=LENGTH_HINT,
                min=max(length.get("min") or 0, 1),
                max=longest,
                step=length.get("step") or 1,
            )
    return options


def with_song(options, chosen):
    """Fill omitted controls without rewriting words or masking an API label."""
    found = _parts(options)
    if not found:
        return chosen
    words, length = found
    result = dict(chosen)
    for option in (words, length):
        if option is None or option["default"] is None or option["name"] in result:
            continue
        if not any(
            str(key).split("(")[0].strip().casefold() == option["label"].casefold()
            for key in chosen
        ):
            result[option["name"]] = option["default"]
    return result
