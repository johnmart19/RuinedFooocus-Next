"""Prompt variations a person would write: a word becomes another of the same kind.

Random words from a dictionary gave "a red fox in privacies snow". Here red becomes
green, snow becomes rain, golden hour becomes blue hour, and the sentence still holds.
"""

import random
import re

KINDS = tuple(
    tuple(part.strip() for part in line.split(","))
    for line in """
red, orange, yellow, green, blue, purple, pink, white, black, brown, teal, turquoise, crimson, golden, silver
blonde, brunette, ginger, white-haired, black-haired, pink-haired, blue-haired
fox, wolf, cat, dog, rabbit, deer, bear, tiger, lion, horse, owl, raven, dragon
kitten, puppy, fawn, duckling, bear cub, fox cub
snow, rain, fog, mist, sand, falling leaves, cherry blossoms, tall grass
snowy, rainy, foggy, misty, sunny, cloudy, stormy, windy
spring, summer, autumn, winter
golden hour, blue hour, midday sun, overcast light, moonlight, candlelight, neon light, soft window light
sunrise, sunset, dawn, dusk, noon, night, midnight
morning, afternoon, evening
forest, meadow, desert, beach, mountain valley, lakeside, jungle, riverbank, canyon, harbor
city, village, seaside town, medieval town, futuristic city
street, alley, rooftop, bridge, courtyard, market square
castle, cathedral, lighthouse, temple, cottage, tower
cafe, library, kitchen, workshop, greenhouse, museum, train station
scarf, hat, hood, necklace, headband, bow tie
dress, kimono, suit, coat, sweater, hoodie, armor, uniform, raincoat
jacket, cardigan, blazer, cape, vest
jeans, shorts, skirt, leggings
boots, sneakers, sandals, high heels
wooden, stone, metal, glass, marble, ceramic, leather, paper
smiling, laughing, serious, surprised, calm, shy, determined
happy, sad, angry, relaxed, curious, proud
sitting, standing, kneeling, leaning, walking, running, dancing, lying down
close-up, portrait, full body, wide shot, view from above, view from below, side view, view from behind
watercolor, oil painting, ink drawing, pencil sketch, pastel drawing, gouache, digital painting
car, motorcycle, bicycle, train, sailing boat, airship
sword, spear, bow, axe, staff, shield
apple, pear, lemon, strawberry, cherry, peach
rose, tulip, sunflower, lily, daisy, poppy
coffee, tea, hot chocolate, lemonade
""".strip().splitlines()
)
# For a prompt without any of these words: something that suits every picture.
ADDITIONS = tuple(
    part.strip()
    for part in """soft morning light, warm evening light, moonlight, overcast light, light mist,
    view from below, view from above, wide shot, close-up, shallow depth of field, long shadows,
    muted colors, vivid colors, after the rain""".split(",")
)
_KIND = {word: kind for kind in KINDS for word in kind}
# Several words first, so "golden hour" is one thing and not a golden something.
_WORD = re.compile(
    r"(?<![\w-])(?:(?P<article>an?) )?(?P<word>"
    + "|".join(re.escape(word) for word in sorted(_KIND, key=len, reverse=True))
    + r")(?![\w-])",
    re.IGNORECASE,
)
# Quoted lettering, wildcards, LoRA tags, alternations and schedules stay as written.
_HELD = re.compile(r"\"[^\"]*\"|“[^”]*”|__[^_\s][^\s]*?__|<[^<>]*>|\[[^\[\]]*\]|\{[^{}]*\}")


def _like(original, word):
    """``word`` in the capitals of ``original``."""
    if len(original) > 1 and original.isupper():
        return word.upper()
    return word[0].upper() + word[1:] if original[0].isupper() else word


def vary(prompt, strength, *, rng=None):
    """``prompt`` with one word or more (``strength`` percent) swapped for its like."""
    rng = rng or random
    held = [match.span() for match in _HELD.finditer(prompt)]
    found = [
        match
        for match in _WORD.finditer(prompt)
        if not any(start < match.end() and match.start() < end for start, end in held)
    ]
    if not strength:
        return prompt
    if not found:
        return f"{prompt.rstrip().rstrip(',.')}, {rng.choice(ADDITIONS)}"
    names = list(dict.fromkeys(match["word"].lower() for match in found))
    chosen = {name for name in names if rng.random() < strength / 100} or {rng.choice(names)}
    # A color or a person named twice changes to the same thing both times.
    swaps = {}
    for name in names:
        if name in chosen:
            taken = set(names) | set(swaps.values())
            free = [word for word in _KIND[name] if word not in taken]
            swaps[name] = rng.choice(free or [word for word in _KIND[name] if word != name])

    out, at = [], 0
    for match in found:
        name = match["word"].lower()
        if name not in swaps:
            continue
        word = swaps[name]
        article = match["article"]
        if article:
            fitting = "an" if word[0] in "aeio" else "a"  # "a uniform".
            article = _like(article, fitting) + " "
        out += [prompt[at : match.start()], article or "", _like(match["word"], word)]
        at = match.end()
    return "".join(out) + prompt[at:]
