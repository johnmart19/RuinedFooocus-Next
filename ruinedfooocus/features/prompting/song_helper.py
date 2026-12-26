"""A song's description and lyrics, improved by a local chat model.

Music models follow what a style sounds like better than its name: asked for "Japanese
Eurobeat" one that never heard it sings a ballad, while tempo, drums and lead synth are clear
to all of them."""

import re

from ruinedfooocus.features.generation import song_text

STYLE = """You describe music for an AI music model. Rewrite the user's style as ONE paragraph in
English of 70 to 130 words. Order: genre and close relatives, tempo in BPM, key if it fits, mood;
drums and bass; lead and harmony instruments; the voice (gender, tone, delivery); what intro,
verse, chorus, bridge and outro do; the mix.
Rules:
- Say how the style SOUNDS (rhythm, instruments, timbre). The model may not know its name.
- Keep everything the user asked for: genre, tempo, language, voice, mood. Contradict nothing.
- Use the playing directions from the lyrics where they are given.
- No artist, song or brand names, no lyrics, no headings, no lists, no comments.
Answer with the paragraph only."""

WRITE = """You write song lyrics for an AI music model. Write a complete song from the user's idea and
style, in the language of the idea unless another is asked for.
Rules:
- Tags on a line of their own, only these: [Intro] [Verse] [Pre-Chorus] [Chorus] [Bridge]
  [Instrumental] [Outro]. Two or three verses, a chorus that returns with the same words.
- One sung phrase per line, 4 to 9 words, with rhyme and an even rhythm.
- Only words that are sung: no directions, no brackets besides the tags, no title, no comments.
- Write numbers and abbreviations as they are spoken.
Answer with the lyrics only."""

TIDY = """You prepare song lyrics for an AI music model. Do NOT rewrite them: keep every line, its words,
its order and its language.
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


def improve_style(style, lyrics="", wish="", model=None):
    if not (style.strip() or wish.strip()):
        raise ValueError("Write a few words about the music first.")
    request = f"Style: {style.strip() or wish.strip()}"
    if found := song_text.directions(lyrics):
        request += "\nPlaying directions from the lyrics: " + "; ".join(found[:24])
    if wish.strip() and style.strip():
        request += f"\nChange: {wish.strip()}"
    text = " ".join(_ask(request, STYLE, model).split())
    return re.sub(r"^(?:style|description)\s*:\s*", "", text, flags=re.I)


def improve_lyrics(style, lyrics="", wish="", model=None):
    """New lyrics from an idea, or the user's own prepared for singing."""
    if not lyrics.strip():
        if not (wish.strip() or style.strip()):
            raise ValueError("Write what the song is about first.")
        idea = wish.strip() or "free choice, fitting the style"
        request = f"Idea: {idea}\nStyle: {style.strip() or 'free choice'}"
        return song_text.plain_lyrics(_ask(request, WRITE, model))
    given = song_text.plain_lyrics(lyrics)
    extra = f"- Also change this, as the user asks: {wish.strip()}\n" if wish.strip() else ""
    result = song_text.plain_lyrics(_ask(given, TIDY.format(wish=extra), model))
    if not extra and same_words(given, result) < SAME_WORDS:
        raise ValueError(
            "The chat model changed your words, so your lyrics stay as they are. Try a larger "
            "model in Chat, or say what to change."
        )
    return result
