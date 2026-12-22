"""What a LoRA's maker says about using it: its Civitai page and example pictures.

A character LoRA knows a face and an outfit, but a prompt with only its trigger word
leaves the outfit to chance and the clothes come out smeared. The tags the maker's own
pictures share are the character; the page often lists outfits and a strength too.
Page text is data: it is shown as plain text and only tags and a number are read from it.
"""

import json
import re
import time
from collections import Counter
from html import unescape

BODY = (
    "hair bangs braid braids twintails ponytail bun ahoge eyes eyebrows eyelashes pupils "
    "heterochromia horns horn ears wings tail halo fangs scar tattoo freckles mole markings"
).split()
CLOTHES = (
    "shirt blouse jacket coat cape cloak robe vest sweater hoodie cardigan top corset bodysuit "
    "skirt dress pants shorts jeans leggings apron uniform serafuku kimono hanfu yukata armor "
    "armour gauntlets gloves mittens sleeves cuffs collar choker necktie tie bow bowtie ribbon "
    "scarf belt sash buttons hat cap hood beret helmet crown tiara headband hairband hairclip "
    "headdress veil mask glasses eyepatch goggles earrings necklace pendant brooch bell cross "
    "jewelry ornament boots shoes heels sandals footwear socks thighhighs pantyhose stockings "
    "kneehighs garter frills lace print"
).split()
# A prompt with one of these dresses the character itself: the usual outfit stays out.
OUTFITS = (
    "dress swimsuit bikini kimono yukata hanfu uniform armor armour pajamas pyjamas suit gown "
    "robe towel naked nude clothes clothing outfit costume cosplay"
).split()
# Fewer shared tags than this is a style or a concept, not a character.
CHARACTER_TAGS = 5
SHARED = 0.6
# Quality words and expressions repeat across pictures too, but are not the character.
_PASSING = re.compile(
    r"(?i)\b(shiny|detailed|beautiful|clean|clear|perfect|best|glowing|closed|half|open|"
    r"rolling|wide|narrowed|empty|crying|constricted)\b"
)
_WORDS = re.compile(r"[^\W_]+")


def _tags(text):
    text = re.sub(r"<[^<>]*>", "", str(text)).replace("\\(", "(").replace("\\)", ")")
    for tag in re.split(r"[,\n]", text):
        tag = re.sub(r"^[([{\s]+", "", tag)
        tag = re.sub(r"(:\s*[\d.]+)?[)\]}\s.]*$", "", tag).replace("_", " ")
        if tag := " ".join(tag.split()).lower():
            yield tag


def _noun(tag):
    """The body part or garment a tag is about, or None."""
    words = _WORDS.findall(tag)
    if not words or len(words) > 4:
        return None
    return next((w for w in reversed(words) if w in BODY or w in CLOTHES), None)


def looks(metadata):
    """The looks and clothes most of the maker's pictures share; [] for a style LoRA."""
    prompts = [
        meta["prompt"]
        for image in (metadata or {}).get("images") or ()
        if isinstance(image, dict)
        and isinstance(meta := image.get("meta"), dict)
        and isinstance(meta.get("prompt"), str)
    ]
    if len(prompts) < 3:
        return []
    seen = Counter()
    for prompt in prompts:
        seen.update(list(dict.fromkeys(_tags(prompt))))
    found = [
        tag
        for tag, count in seen.items()
        if count >= SHARED * len(prompts) and _noun(tag) and not _PASSING.search(tag)
    ]
    return found if len(found) >= CHARACTER_TAGS else []


def missing_looks(prompt, tags):
    """The tags to add to a prompt. What the prompt says itself wins: "red hair" keeps
    "pink hair" out, and a dress keeps the usual clothes out."""
    words = set(_WORDS.findall(prompt.lower()))
    dressed = any(word in words for word in OUTFITS)
    result = []
    for tag in tags:
        noun = _noun(tag)
        if noun in words or tag in prompt.lower() or (dressed and noun in CLOTHES):
            continue
        result.append(tag)
    return result


def page_text(description):
    text = re.sub(r"(?i)<br\s*/?>|</(p|li|h\d|ul|ol|pre|div)>", "\n", str(description or ""))
    text = unescape(re.sub(r"<[^>]*>", " ", text[:200000]))
    lines = (" ".join(line.split()) for line in text.split("\n"))
    return "\n".join(line for line in lines if line)[:6000]


def own_section(text, version, others):
    """A page about several versions: the part for this one, by its headings."""
    names = [name for name in {version, *others} if name]
    sections = {None: []}
    current = None
    for line in text.split("\n"):
        for name in names:
            if re.match(rf"(?i){re.escape(name)}\s*(version)?\s*:$", line):
                current = name
        sections.setdefault(current, []).append(line)
    return "\n".join(sections.get(version) or sections[None])


def outfits(text):
    """[{label, words}] for the outfit and prompt lists a page gives."""
    found, lines = [], text.split("\n")
    for index, line in enumerate(lines):
        match = re.match(
            r"(?i)((?:[\w' -]{0,30}\b)?(?:outfit|costume|clothes|clothing|appearance|base prompt)"
            r"\s?\d*\b[^:]{0,40}):?\s*(.*)$",
            line,
        )
        if not match:
            continue
        words = match[2] or (lines[index + 1] if index + 1 < len(lines) else "")
        tags = [tag.strip() for tag in words.split(",") if tag.strip()]
        if len(tags) >= 3 and all(len(tag.split()) <= 6 for tag in tags):
            found.append({"label": match[1].strip()[:60], "words": ", ".join(tags)[:800]})
    return found[:12]


def strength(text):
    """The one strength a text recommends (the middle of a range), else None."""
    values = set()
    pattern = r"(?i)\b(?:strength|weight)s?\s*[:=]?\s*(\d(?:\.\d+)?)(?:\s*[-~–]\s*(\d(?:\.\d+)?))?"
    for low, high in re.findall(pattern, text):
        value = (float(low) + float(high or low)) / 2
        if 0 < value <= 2:
            values.add(round(value * 20) / 20)
    return values.pop() if len(values) == 1 else None


def _page(models, name, metadata):
    """The model page's description and version names: cached, else read once online."""
    from ruinedfooocus.core.config_io import save_json
    from ruinedfooocus.core.model_cache import model_cache_file

    model_id = metadata.get("modelId")
    path = models.get_file("loras", name)
    if type(model_id) is not int or model_id <= 0 or path is None:
        return {}
    record = model_cache_file(models, "loras", path, source=path).with_suffix(".page.json")
    try:
        page = json.loads(record.read_text(encoding="utf-8"))
        if page.get("id") == model_id:
            return page
    except (OSError, ValueError, AttributeError):
        pass
    if models.offline:
        return {}
    from ruinedfooocus.features.models.model_sources import civitai_metadata

    try:
        model = civitai_metadata(f"models/{model_id}")
        page = {
            "id": model_id,
            "read": int(time.time()),
            "description": page_text(model.get("description")),
            "versions": [str(v.get("name") or "") for v in model.get("modelVersions") or ()],
        }
        save_json(record, page)
    except Exception:  # No connection or a removed page: the examples still help.
        return {}
    return page


def notes(models, name):
    path = models.get_file("loras", name)
    metadata = (models.get_models_by_path("loras", path, fetch=False) if path else None) or {}
    page = _page(models, name, metadata)
    version = str(metadata.get("name") or "")
    text = page.get("description") or ""
    own = own_section(text, version, page.get("versions") or ())
    about = page_text(metadata.get("description"))
    return {
        "name": name,
        "looks": looks(metadata),
        "outfits": outfits(own) or outfits(about),
        "strength": strength(about) or strength(own),
        "text": "\n".join(part for part in (text, about) if part),
    }
