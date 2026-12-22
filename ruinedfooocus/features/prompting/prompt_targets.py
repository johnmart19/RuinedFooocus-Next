"""How Image to prompt writes for each popular image model.

A picture needs another prompt for each: Danbooru tags led by the maker's quality tags
for anime models, plain sentences for models with a language-model encoder, exact words
in quotes for those that can letter. The wording follows the makers' own guides."""

from dataclasses import dataclass

_SENTENCES = "Write natural, flowing sentences, not tags, and no quality words such as 'masterpiece' or '8k'. "
_LOOK = (
    "Open with the framing and the technique, because they decide the result: how much of the "
    "subject is visible and what the edges cut off (extreme close-up of the face, waist up, full "
    "body), the camera angle or tilt, then how it is drawn (flat cel shading, rough visible brush "
    "strokes, paint splatter, film photo), its contrast and its main colors. "
)
_WORDS = (
    "If the image contains readable words, repeat them exactly in double quotes and say where they are. "
    "Never invent words. "
)


@dataclass(frozen=True)
class Target:
    key: str
    label: str
    families: tuple[str, ...]  # parts of a family's name, lower case
    style: str  # the prompt style this model reads best
    lead: str = ""  # quality tags its maker puts first
    guide: str = ""  # added to the vision model's instruction


TARGETS = (
    Target(
        "anima",
        "Anima",
        ("anima",),
        "tags",
        "masterpiece, best quality, score_7, safe",
        "Use lowercase Danbooru tags with spaces, then one short sentence for what tags cannot say.",
    ),
    Target(
        "illustrious",
        "Illustrious",
        ("illustrious",),
        "tags",
        "masterpiece, best quality, amazing quality, very aesthetic, absurdres",
        "Use only Danbooru tags.",
    ),
    Target(
        "noobai",
        "NoobAI",
        ("noobai",),
        "tags",
        "masterpiece, best quality, newest, absurdres, highres, safe",
        "Use only Danbooru tags.",
    ),
    Target(
        "pony",
        "Pony",
        ("pony",),
        "tags",
        "score_9, score_8_up, score_7_up, source_anime",
        "Use only Danbooru tags.",
    ),
    Target(
        "sdxl",
        "SDXL",
        ("sdxl", "sd 1", "sd1", "sd15"),
        "concise",
        "",
        "Write short comma-separated phrases, at most 50 words: medium, subject, setting, light, style. ",
    ),
    Target(
        "flux",
        "FLUX",
        ("flux",),
        "flux",
        "",
        _SENTENCES + _LOOK + "Then the main subject, setting, details, light and mood. " + _WORDS,
    ),
    Target(
        "ideogram",
        "Ideogram 4.6",
        ("ideogram",),
        "detailed",
        "",
        _SENTENCES + _LOOK + "Then the subject, the layout and where each element sits. " + _WORDS,
    ),
    Target(
        "qwen",
        "Qwen Image",
        ("qwen",),
        "detailed",
        "",
        _SENTENCES + _LOOK + "Describe the scene from the overall view to the details. " + _WORDS,
    ),
    Target(
        "krea",
        "Krea 2",
        ("krea",),
        "detailed",
        "",
        _SENTENCES
        + _LOOK
        + "Write one long, specific paragraph: medium, subject, clothing, light, color grading "
        "and texture. " + _WORDS,
    ),
    Target(
        "zimage",
        "Z-Image",
        ("zimage", "z-image", "z image"),
        "detailed",
        "",
        _SENTENCES
        + _LOOK
        + "Be concrete about the subject, the light and the camera or medium. "
        + _WORDS,
    ),
    Target(
        "moss",
        "MOSS Image",
        ("moss",),
        "detailed",
        "",
        _SENTENCES + _LOOK + "Describe subject, action, setting and style. " + _WORDS,
    ),
    Target(
        "natural",
        "Other models (plain sentences)",
        (),
        "detailed",
        "",
        _SENTENCES + _LOOK + _WORDS,
    ),
)
BY_KEY = {target.key: target for target in TARGETS}


def for_family(family) -> Target:
    """The target for a checkpoint family (Civitai's name or ComfyUI's class)."""
    name = str(family or "").casefold()
    return next(
        (target for target in TARGETS if any(part in name for part in target.families)),
        BY_KEY["natural"],
    )


def finish(text, target) -> str:
    """Put the maker's quality tags in front of a tag prompt, once."""
    text = (text or "").strip()
    if not target or not target.lead or not text:
        return text
    lead = [tag.strip() for tag in target.lead.split(",")]
    known = {tag.casefold() for tag in lead}
    rest = [tag.strip() for tag in text.split(",") if tag.strip().casefold() not in known]
    return ", ".join(lead + [tag for tag in rest if tag])
