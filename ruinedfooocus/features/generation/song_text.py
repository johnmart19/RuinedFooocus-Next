"""Lyrics as the music models know them: plain section tags, and no stage directions to sing.

Lyrics written for other services say "(20-30 s instrumental - bass + cowbell)" or
"[Hook 2 - darker, wider imagery]". A model that only knows [Chorus] sings such words, or
mumbles them."""

import re

# What a tag starts with, in the words of the models' own examples. The first match wins.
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
_SPOKEN = re.compile(
    r"^\s*(?:drop phrase|vocal chops?|spoken|whispered)\s*\([^)\n]*\)\s*:\s*$", re.I
)
_PLAYS = re.compile(
    r"instrumental|\bsolo\b|\bdrops?\b|\bbeats?\b|synth|drums?\b|\bbass\b|\b808s?\b|guitar|hi-hats",
    re.I,
)
# "(Voice: radio filter)", "(whispered, panning)": how, not what.
_MANNER = re.compile(r"^\s*(?:sound|voice|vocals?|whispered|spoken|shouted|aggressive)\b", re.I)
# A heading without brackets: "Verse 1", "Chorus / Drop Hook", "Intro - acoustic guitar".
_HEADING = re.compile(
    r"^\s*((?:final |last )?(?:intro|outro|verse|pre[ -]?chorus|post[ -]?chorus|chorus|hook|bridge"
    r"|drop|solo|instrumental)(?: \d+)?)\s*(?:$|:\s*$|[/(]|[-–—]\s)",
    re.I,
)
_NO_PART = re.compile(r"(?:end|whisper|shout|scream|spoken|sfx|silence)\w*$", re.I)
# A verse on one line: where the next sung line begins, by its capital letter.
_LONG_LINE = 90
_NEXT_LINE = re.compile(r"(?<=[\w,.;!?…'’\"”]) (?=[A-ZА-ЯЁ][\w'’]*)(?!I\b|I['’])")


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


def _sung(line):
    """A line's words without its asides on how it is played; a long one as several."""

    def kept(found):
        plays = _PLAYS.search(found[1]) or _MANNER.match(found[1])
        return " " if plays else found[0]

    line = re.sub(r"[ \t]+", " ", _ASIDE.sub(kept, line)).strip()
    return _NEXT_LINE.sub("\n", line) if len(line) > _LONG_LINE else line


def plain_lyrics(text):
    """The words to sing under plain tags; directions become an instrumental part or go."""
    lines = []

    def tag(name):
        # Two directions in a row are one part.
        last = next((line for line in reversed(lines) if line.strip()), "")
        if last != f"[{name}]":
            lines.append(f"[{name}]")

    for line in str(text or "").splitlines():
        if _SPOKEN.match(line):
            continue
        alone = _ASIDE.fullmatch(line.strip())
        if alone:
            if _PLAYS.search(alone[1]):
                tag("Instrumental")
            continue
        if heading := _HEADING.match(line):
            tag(section(heading[1]) or heading[1])
            continue
        # Tags and words may share a line: "[Verse 1] [Heavy guitars] Drifting through".
        parts = _TAG.split(line)
        names, words = parts[1::2], [parts[0], *parts[2::2]]
        named = False  # "[Outro] [Halftime breakdown]" is one part.
        for number, piece in enumerate(words):
            if number:
                name = names[number - 1].strip()
                if plain := section(name):
                    if not named:
                        tag(plain)
                    named = True
                elif len(names) == 1 and not any(map(str.strip, words)) and " " not in name:
                    if not _NO_PART.match(name):
                        tag(name)
            if sung := _sung(piece):
                named = False
                lines += sung.split("\n")
        if not line.strip():
            lines.append("")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def directions(text):
    """What lyrics say about the sound ("Bass guitar chugging"), which ``plain_lyrics`` drops."""
    found = []
    tags, asides = _TAG.findall(str(text or "")), _ASIDE.findall(str(text or ""))
    for number, name in enumerate((*tags, *asides)):
        words = name.strip()
        if number >= len(tags) and not (_PLAYS.search(words) or _MANNER.match(words)):
            continue  # A sung echo: "(I'm just a ghost)".
        if section(words):  # "Bridge: drums drop out" says something after the part's name.
            words = re.sub(r"^[^:|–—]*(?:[:|–—]\s*|$)", "", words).strip()
        elif not (_PLAYS.search(words) or _MANNER.match(words) or len(words.split()) > 2):
            continue
        if words and words not in found:
            found.append(words)
    return found


# A song of this length fits most lyrics; the models that write one end it with its words.
LENGTH = 240
LENGTH_HINT = "Maximum length in seconds. The model may finish earlier."
LYRICS_HINT = (
    "The words to sing. Put [Verse], [Chorus], [Bridge] or [Instrumental] on a line of its own."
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


def plain_options(options, template_id=""):
    """The same two controls for every model that sings: empty lyrics instead of the author's
    sample song, and a length under one name that starts at a whole song."""
    if found := _parts(options):
        words, length = found
        words.update(label="Lyrics", default="", info=LYRICS_HINT, multiline=True)
        if length is not None:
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
        if option is None or option["name"] in result:
            continue
        if not any(
            str(key).split("(")[0].strip().casefold() == option["label"].casefold()
            for key in chosen
        ):
            result[option["name"]] = option["default"]
    return result
