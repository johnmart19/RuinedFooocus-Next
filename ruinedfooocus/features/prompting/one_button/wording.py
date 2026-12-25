"""Grammar of One Button prompts, and the user's own words kept out of it."""

import re

# A wildcard of the generator ("-animal-") inside a typed subject.
SUBJECT_WILDCARD = re.compile(r"(?<!\w)-[a-z]+-(?!\w)|subject", re.I)
# Words written with a vowel but spoken with a consonant ("a unicorn"), and the other way.
_NOT_AN = r"(?:eu|ewe|one(?![a-z])|once|uni(?![nm]|den)|us[aeu]|ut[eio]|ubi|ur[aiou]|uk|ufo|u-)"
_VOWEL_SOUND = re.compile(rf"(?!{_NOT_AN})[aeiou]|hour|honest|heir|honou?r|8", re.I)
_ARTICLE = re.compile(r"(?<![\w'-])a (?=(\S+))")
# After these the "a" is a letter or a grade, not an article.
_NO_ARTICLE = re.compile(r"(?:and|as|at|if|in|is|it|of|on|or)\b", re.I)


def typed_pieces(text):
    """The parts of a typed subject that are plain text, longest first."""
    if "OR(" in text:
        return []
    pieces = {part.strip(" ,") for part in SUBJECT_WILDCARD.split(text)}
    return sorted((part for part in pieces if part), key=len, reverse=True)


def fix_articles(text):
    """ "a old ship" -> "an old ship"; "a unicorn" stays."""

    def article(match):
        word = match.group(1)
        return "an " if _VOWEL_SOUND.match(word) and not _NO_ARTICLE.match(word) else "a "

    return _ARTICLE.sub(article, text)


def hold_text(text, pieces):
    """(text with a marker in place of each typed piece, function that puts them back)."""
    held = []

    def hold(match):
        held.append(match.group())
        # The marker starts with the sound of the piece, for the "a" or "an" before it.
        first = "oq" if _VOWEL_SOUND.match(match.group()) else "zq"
        return f"{first}{len(held) - 1}qz"

    for piece in pieces:
        text = re.sub(rf"(?<!\w){re.escape(piece)}(?!\w)", hold, text)

    def put_back(result):
        for index in reversed(range(len(held))):
            result = re.sub(
                rf"[oz]q{index}qz", lambda _match, index=index: held[index], result, flags=re.I
            )
        return result

    return text, put_back
