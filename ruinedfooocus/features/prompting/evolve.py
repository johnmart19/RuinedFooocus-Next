"""Prompt evolution: variants of a prompt that keep its prompt syntax intact."""

import random
import re

from ruinedfooocus.features.prompting.wildcards import wildcard_word_index
from ruinedfooocus.features.prompting.token_variation import (
    map_prompt_words,
    randomize_tokens,
    safe_token_vocabulary,
)

HELD = "zqheld{}zq"
# Words that hold a prompt together: swapping "in" for a random word gave
# "a red fox nontoxic a snowy forest". Only the other words vary.
FUNCTION_WORDS = frozenset(
    """a an the and or but nor of in on at to for from with without by into onto
    over under above below between behind beside near through during after before
    as is are was were be been being it its this that these those he she they we
    you i his her their our your my me him them us not no very so than then""".split()
)


def keep_prompt_syntax(prompt, vary):
    """Vary the words of a prompt while its alternation and schedules stay as written.

    The One Button variant rewrites words wherever they are, which turned
    [cat:dog:0.5] and {red|blue} into plain, different text.
    """
    held = []

    def hold(match):
        held.append(match.group(0))
        return HELD.format(len(held) - 1)

    result = vary(re.sub(r"\[[^\[\]]*\]|\{[^{}]*\}", hold, prompt))
    for index, text in enumerate(held):
        marker = re.compile(re.escape(HELD.format(index)), re.IGNORECASE)
        if not marker.search(result):
            # The generator dropped the placeholder; the syntax is kept, not lost.
            result = result.rstrip(", ") + ", " + text
        else:
            result = marker.sub(lambda _match, text=text: text, result, count=1)
    return result


def randomize_words(prompt, strength, *, rng=None):
    rng = rng or random
    words, vocabulary = wildcard_word_index()

    def replace(match):
        word = match.group()
        if (
            words
            and word not in ("AND", "BREAK")
            and word.lower() not in FUNCTION_WORDS
            and not word.isdigit()
            and word.lower() in vocabulary
            and rng.random() < strength / 100
        ):
            return rng.choice(words)
        return word

    return map_prompt_words(prompt, replace)


def prompt_variants(prompt, mode, strength, count=5, *, tokenizer=None):
    """Return an exact parent plus count-1 alternatives; the UI supports up to nine."""
    if not prompt.strip():
        raise ValueError("Type a prompt before previewing variations.")
    if isinstance(count, bool) or int(count) != count or not 1 <= count <= 9:
        raise ValueError("Choose between 1 and 9 candidates, including the parent.")
    if not 0 <= float(strength) <= 100:
        raise ValueError("Variation strength must be between 0 and 100.")
    if mode == "Words":
        create = lambda: randomize_words(prompt, strength)
    elif mode == "Tokens":
        if tokenizer is None:
            raise ValueError(
                "Tokens needs a compatible cached tokenizer for the selected image model. No encoder is loaded by this tool."
            )
        candidates = safe_token_vocabulary(tokenizer) if strength and count > 1 else None
        create = lambda: randomize_tokens(prompt, strength, tokenizer, candidates=candidates)
    elif mode == "One Button":
        from ruinedfooocus.features.prompting.one_button.build_dynamic_prompt import (
            createpromptvariant,
        )

        create = lambda: keep_prompt_syntax(
            prompt,
            lambda text: createpromptvariant(
                text, max(int(strength / 10), 3), advancedprompting=False
            ),
        )
    else:
        raise ValueError("Choose Words, Tokens or One Button variation.")
    variants = [prompt]
    for _ in range(int(count) - 1):
        # A low strength often changes nothing; a candidate equal to the parent
        # or an earlier one is not a variation, so try a few more times.
        for _attempt in range(8):
            candidate = create()
            if candidate not in variants:
                break
        variants.append(candidate)
    return variants
