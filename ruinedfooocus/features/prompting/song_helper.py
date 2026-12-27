"""A song's description and lyrics, improved by a local chat model.

Each music model was trained on another kind of text. What is asked for here follows the
makers' own guides: a short line for YuE2 (INFERENCE.md of RS-FTW), a caption in three parts for
MiniMax Music 3 (music-caption-rewriter), section tags with short notes for ACE Music
(PROMPTING.md) and ACE-Step 1.5 (Tutorial.md)."""

import re

from ruinedfooocus.features.generation import song_text

_RULES = """
Rules:
- Say how the music SOUNDS (rhythm, instruments, timbre). The model may not know a style's name.
- Keep everything the user asked for: genre, tempo, key, language, voice, mood. Contradict nothing.
- For instrumental music say so and describe no voice. Otherwise describe the voice asked for.
- Use the playing directions from the lyrics where they are given.
- No artist, song or brand names, no lyrics, no comments.
"""
STYLES = {
    "yue2": """You describe music for the AI music model YuE2. Rewrite the user's style as ONE line in
English of 12 to 35 words, parts separated by commas, in this order: the language that is sung (or
Instrumental), genre, voice, main instruments, mood, key, tempo in BPM.
Example: Russian, dark folk rock, low male voice, cello, frame drum, brooding, D minor, 84 BPM
""",
    "minimax": """You describe music for the AI music model MiniMax Music 3. Rewrite the user's style in
English as a caption of 180 to 350 words with exactly these three parts, each starting with its name:
Global Metadata: genre and subgenres, tempo in BPM, key if it fits, how the emotion develops, the
sound of the production.
Vocal Details: gender, register, timbre and delivery of the voice, harmonies, effects. For
instrumental music say that it is instrumental and which instrument leads.
Arrangement: section by section (intro, verse, chorus, bridge, outro), which instruments enter,
leave or change.
""",
    "": """You describe music for an AI music model. Rewrite the user's style as ONE paragraph in
English of 60 to 110 words. Order: genre and close relatives, tempo in BPM, key if it fits, mood;
drums and bass; lead and harmony instruments; the voice (gender, tone, delivery); what intro,
verse, chorus, bridge and outro do; the mix.
""",
}
_PLAIN_TAGS = "[Intro] [Verse] [Pre-Chorus] [Chorus] [Bridge] [Instrumental] [Outro]"
TAGS = {
    "yue2": f"only these: {_PLAIN_TAGS}",
    "minimax": f"only these: {_PLAIN_TAGS} [Solo]",
    "": f"{_PLAIN_TAGS}, each with a short note on the arrangement after a dash where it helps, "
    "such as [Verse 1 - soft piano, close voice] or [Guitar Solo]",
}

WRITE = """You write song lyrics for an AI music model. Write a complete song from the user's idea and
style, in the language of the idea unless another is asked for.
Rules:
- Tags on a line of their own: {tags}.
- Two or three verses, a chorus that returns with the same words, written out each time.
- One sung phrase per line, 4 to 9 words, with rhyme and an even rhythm.
- Only words that are sung: no title, no comments. Backing vocals may stand in (round brackets).
- Write numbers and abbreviations as they are spoken.
Answer with the lyrics only."""

TIDY = """You prepare song lyrics for an AI music model. Do NOT rewrite them: keep every line, its words,
its order, its punctuation, its (backing vocals), its repetitions and its language.
Only do this:
- Write abbreviations, numbers and symbols as they are spoken, in the language of their line
  ("DnB" is "drum and bass", in a Russian line "\u0434\u0440\u0430\u043c-\u043d-\u0431\u044d\u0439\u0441").
- Break a line that is too long to sing in one breath into two.
- Put a missing tag such as [Verse] or [Chorus] on a line of its own before its part.
{wish}Answer with the lyrics only, without comments."""

# So much of the words has to come back when only tidying was asked for.
SAME_WORDS = 0.9
LONGEST = 6000  # Tokens: long lyrics and some thinking.


def _answer(text):
    """The answer without the frame small models put around it."""
    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S).strip()
    text = re.sub(r"^```\w*\n|\n?```$", "", text).strip()
    return text.strip('"\u201c\u201d ').strip()


def _words(text):
    plain = re.sub(r"\[[^\]]*\]", " ", text).lower()
    return re.findall(r"[^\W\d_]+", plain)


def same_words(before, after):
    """The share of the words before that are still there, each as often as it was."""
    from collections import Counter

    old, new = Counter(_words(before)), Counter(_words(after))
    return sum((old & new).values()) / max(1, sum(old.values()))


def _ask(request, instruction, model):
    from ruinedfooocus.features.prompting.local_model import run_prompt

    try:
        answer = _answer(run_prompt(request, instruction=instruction, write=LONGEST, model=model))
    except RuntimeError as error:
        detail = " ".join(str(error).split())[:240]
        raise ValueError(
            "The chat model could not help. Choose or download a model in Chat, then try "
            "again. " + detail
        ) from error
    if not answer:
        raise ValueError("The chat model gave no usable answer. Try again or choose a larger one.")
    return answer


def _with_facts(style, text):
    """``text`` with the tempo and key of ``style``: small chat models change them."""
    from ruinedfooocus.backends.comfy import song_facts

    wanted, found = song_facts.stated(style), song_facts.stated(text)
    if "bpm" in wanted and found.get("bpm", wanted["bpm"]) != wanted["bpm"]:
        text = re.sub(r"\d{2,3}(?=\s*BPM)", str(wanted["bpm"]), text, flags=re.I)
    if "keyscale" in wanted and found.get("keyscale", wanted["keyscale"]) != wanted["keyscale"]:
        text = text.replace(found["keyscale"], wanted["keyscale"])
    return text


def writer_of(checkpoint):
    """Which guide a music model follows: "yue2", "minimax", "ace" or "" for others."""
    from ruinedfooocus.backends.audiocpp import models
    from ruinedfooocus.features.generation import comfy_templates

    spec, _ = models.find_package(str(checkpoint))
    family = str((spec or {}).get("family") or comfy_templates.native_class(checkpoint) or "")
    family = family.replace("_", "").lower()
    return next((name for name in ("yue2", "minimax", "ace") if name in family), "")


def improve_style(style, lyrics="", wish="", model=None, writer=""):
    if not (style.strip() or wish.strip()):
        raise ValueError("Write a few words about the music first.")
    request = f"Style: {style.strip() or wish.strip()}"
    if found := song_text.directions(lyrics):
        request += "\nPlaying directions from the lyrics: " + "; ".join(found[:24])
    if wish.strip() and style.strip():
        request += f"\nChange: {wish.strip()}"
    end = "Answer with the caption only." if writer == "minimax" else "Answer with the text only."
    text = _ask(request, STYLES.get(writer, STYLES[""]) + _RULES + end, model)
    # "[*#]": the frame of a chat answer; a sharp stands right behind its note.
    text = _with_facts(style, re.sub(r"\*+|(?<![A-G])#+", "", text))
    if writer == "minimax":  # Its three parts stay on lines of their own.
        text = re.sub(r"\n\s*\n+", "\n", text).strip()
        return re.sub(r"(Global Metadata|Vocal Details|Arrangement)\s*:?\s*\n?", r"\1: ", text)
    return re.sub(r"^(?:style|description)\s*:\s*", "", " ".join(text.split()), flags=re.I)


def _lyrics(text):
    """The lyrics alone: a tag in the bold letters of a chat answer is a plain tag."""
    text = re.sub(r"\*+(\[[^\]\n]+\])\*+", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def improve_lyrics(style, lyrics="", wish="", model=None, writer=""):
    """New lyrics from an idea, or the user's own prepared for singing."""
    if not lyrics.strip():
        if not (wish.strip() or style.strip()):
            raise ValueError("Write what the song is about first.")
        idea = wish.strip() or "free choice, fitting the style"
        request = f"Idea: {idea}\nStyle: {style.strip() or 'free choice'}"
        return _lyrics(_ask(request, WRITE.format(tags=TAGS.get(writer, TAGS[""])), model))
    extra = f"- Also change this, as the user asks: {wish.strip()}\n" if wish.strip() else ""
    result = _lyrics(_ask(lyrics.strip(), TIDY.format(wish=extra), model))
    if not extra and same_words(lyrics, result) < SAME_WORDS:
        raise ValueError(
            "The chat model changed your words, so your lyrics stay as they are. Try a larger "
            "model in Chat, or say what to change."
        )
    return result


def move_notes(lyrics, writer=""):
    """(the lyrics without playing notes, the notes). ACE models read notes in a tag."""
    tags = writer != "ace"
    notes = song_text.directions(lyrics, tags)
    return (song_text.without_directions(lyrics, tags) if notes else lyrics), notes
