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
    "skinned heterochromia horns horn ears wings tail halo fangs scar tattoo freckles mole markings"
).split()
CLOTHES = (
    "shirt blouse jacket coat cape cloak robe vest sweater hoodie cardigan top corset bodysuit "
    "skirt dress pants shorts jeans leggings apron uniform serafuku kimono hanfu yukata armor "
    "armour gauntlets gloves mittens sleeves cuffs collar choker necktie tie bow bowtie ribbon "
    "scarf belt sash buttons hat cap hood beret helmet crown tiara headband hairband hairclip "
    "headdress veil mask glasses eyepatch goggles earrings necklace pendant brooch bell cross "
    "jewelry ornament armband armlet bracelet sash pouch boots shoes heels sandals footwear socks thighhighs pantyhose stockings "
    "kneehighs garter frills lace print"
).split()
# What a look is called by: the large pieces.
GARMENTS = set(
    "shirt blouse jacket coat cape cloak robe vest sweater hoodie cardigan top corset bodysuit "
    "skirt dress pants shorts jeans leggings apron uniform serafuku kimono hanfu yukata armor "
    "armour bikini swimsuit".split()
)
# Small things people know a character by. They stay when the clothes change.
KEPT = set(
    "hairband headband hairclip hairclips hairpin earring earrings glasses eyepatch blindfold "
    "headset headphones monocle "
    # Of the body as well, in words that are no part of it by themselves.
    "mark marks sidelock sidelocks fingernails claws whiskers beard mustache stubble eyeliner "
    "eyeshadow makeup".split()
)
_HAIRSTYLE = re.compile(r"\b(side up|(hime|bob|pixie|bowl|undercut) ?cut|undercut|mohawk)\b")
# A prompt with one of these dresses the character itself: the usual outfit stays out.
OUTFITS = (
    "dress swimsuit bikini kimono yukata hanfu uniform armor armour pajamas pyjamas suit gown "
    "robe towel naked nude topless clothes clothing outfit costume cosplay underwear lingerie "
    "bra panties hoodie sweater jacket coat jeans shorts skirt shirt blouse swimwear nightgown "
    "sleepwear wearing wears dressed raincoat poncho overalls tracksuit sportswear spacesuit "
    "wetsuit leotard tuxedo sundress nightdress cheongsam qipao toga tunic habit scrubs"
).split()
# Fewer shared tags than this is a style or a concept, not a character.
CHARACTER_TAGS = 5
SHARED = 0.6
# Quality words and expressions repeat across pictures too, but are not the character.
_PASSING = re.compile(
    r"(?i)\b(shiny|detailed|beautiful|clean|clear|perfect|best|glowing|closed|half|open|"
    r"rolling|wide|narrowed|empty|crying|constricted)\b"
)
# Raised when a stored page record gains fields, so it is read again.
PAGE_FORMAT = 2
_WORDS = re.compile(r"[^\W_]+")


# Never added by itself; the buttons still offer them.
_ADULT = re.compile(
    r"(?i)\b(panties|underwear|bra|lingerie|nipples?|nude|naked|topless|cleavage|breasts?|ass|"
    r"peek|penis|pussy|sex|cum|nsfw|explicit|sensitive|questionable)\b"
)


def _tags(text):
    """The tags of a prompt in lower case, without weights and escapes."""
    text = re.sub(r"<[^<>]*>", "", str(text)).replace("\\(", "(").replace("\\)", ")")
    for tag in re.split(r"[,\n]", text):
        tag = tag.strip()
        # "(red hair:1.2)" and halves of a weighted group; "lena (blue harbour)" stays.
        if tag.startswith(("(", "[")) or tag.count("(") < tag.count(")"):
            tag = re.sub(r"^[(\[]+", "", re.sub(r"(:\s*[\d.]+)?[)\]]+$", "", tag))
        if tag := " ".join(tag.split()).strip(" .").lower():
            yield tag


def _has(prompt, tag):
    return re.search(rf"(?<!\w){re.escape(tag)}(?!\w)", prompt) is not None


def _noun(tag):
    """The body part or garment a tag is about, or None."""
    words = _WORDS.findall(tag)
    if not words or len(words) > 7:
        return None
    for word in reversed(words):
        # "glove" and "belts" as well as "gloves" and "belt".
        for form in (word, word + "s", word.removesuffix("s")):
            if form in BODY or form in CLOTHES:
                return form
    return None


def _keeps(tag):
    """Whether a tag belongs to the character in any outfit: its body or its hair pieces."""
    return (
        _noun(tag) in BODY
        or bool(({"hair"} | KEPT) & set(_WORDS.findall(tag)))
        or bool(_HAIRSTYLE.search(tag))
    )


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
        seen.update({tag.replace("_", " ") for tag in _tags(prompt)})
    found = [
        tag
        for tag, count in seen.items()
        if count >= SHARED * len(prompts) and _noun(tag) and not _PASSING.search(tag)
    ]
    order = {tag.replace("_", " "): n for n, tag in reversed([*enumerate(_tags(prompts[0]))])}
    found.sort(key=lambda tag: (order.get(tag, len(order)), tag))
    return found if len(found) >= CHARACTER_TAGS else []


# "Keep red eyes", "better eyes in v2": about using the LoRA, not about the character.
_INSTRUCTION = re.compile(
    r"(add|keep|use|restate|replace|remove|better|cleaner|improved|fixed|more|less|no|if|for)\b"
)


def described_looks(text):
    """The looks a maker describes in a sentence: "The trigger carries her: the long red
    hair, the black curved horns and the purple eyes"."""
    body = "|".join(BODY)
    found = {}
    for sentence in re.split(r"(?<=[a-z)])\.\s|\n", text):
        if not re.search(
            r"(?i)\b(trigger|baked|bakes|identity|carries|character lora)\b", sentence
        ):
            continue
        for part in re.split(r"[,:;—–()]|\s-\s|\band\b|\bwith\b", sentence.lower()):
            words = re.sub(r"\b(the|her|his|their|its|a|an|very)\b", " ", part)
            words = " ".join(words.split())
            if match := re.match(rf"((?:[a-z][a-z'-]*[ -]){{1,5}}(?:{body}))\b", words):
                if not _INSTRUCTION.match(match[1]):
                    found[match[1]] = None
    return list(found)[:10] if len(found) >= 2 else []


def missing_looks(prompt, tags):
    """The tags to add to a prompt. What the prompt says itself wins: "red hair" keeps
    "pink hair" out, and a dress keeps the usual clothes out."""
    words = set(_WORDS.findall(prompt.lower()))
    dressed = any(word in words for word in OUTFITS)
    result = []
    for tag in tags:
        noun = _noun(tag)
        if (
            noun in words
            or tag in prompt.lower()
            or (dressed and noun in CLOTHES and not _keeps(tag))
        ):
            continue
        result.append(tag)
    return result


def automatic_words(prompt, groups, shared=(), outfit="", own_clothes=False):
    """What to put in front of a prompt so the LoRA's character looks right.

    ``groups`` are its trigger word lists as Civitai shows them, in one of two styles:
    every list is a complete look with its own trigger ("ex1mp, brown hair, white beret"),
    or the first is the character and the others are outfits. The outfit whose trigger the
    prompt has is used, else the first one, unless the prompt dresses the character itself.
    ``shared`` are the looks() of the maker's pictures, for lists that name no looks.
    ``outfit`` is the usual_outfit() from the maker's page, for lists that name no clothes:
    a bare trigger leaves the clothes to chance, often to almost none.
    ``own_clothes``: the user wants the character without its usual outfit.
    """
    prompt = ", ".join(_tags(prompt))
    lists = [list(dict.fromkeys(_tags(group))) for group in groups]
    # Some makers add a joke in upside-down letters.
    lists = [tags for tags in lists if tags and not re.search(r"[\u0250-\u02af]", "".join(tags))]

    def clothes(tags):
        return sum(_noun(tag) in CLOTHES for tag in tags)

    def chosen(index):
        own = [
            t for t in lists[index] if all(t not in x for i, x in enumerate(lists) if i != index)
        ]
        found = [tag for tag in own if _has(prompt, tag)]
        return any(not _noun(tag) for tag in found) or len(found) >= 3

    words = set(_WORDS.findall(prompt))
    dressed = own_clothes or any(word in words for word in OUTFITS)
    picked = next((i for i in range(1, len(lists)) if chosen(i)), None)
    complete = bool(lists) and clothes(lists[0]) >= 3
    # A whole look is in the prompt already, maybe edited: what was taken out stays out.
    written = {
        index
        for index, tags in enumerate(lists)
        if len(tags) >= 4 and sum(_has(prompt, tag) for tag in tags) >= len(tags) / 2
    }
    if any(sum(_noun(tag) in BODY for tag in lists[index]) >= 2 for index in written):
        return []
    used = []
    # A picked list that repeats the character's looks stands on its own.
    restated = picked and (complete or len(set(lists[0]) & set(lists[picked])) >= 3)
    if lists and not restated:
        used += lists[0]
    if picked and picked not in written:
        used += lists[picked]
    elif lists and not picked and not complete and not dressed and not clothes(shared) >= 3:
        used += next((tags for tags in lists[1:] if clothes(tags) >= 3), [])
        if len(words & set(CLOTHES)) < 2 and clothes(used) < 2:
            used += [tag for tag in _tags(outfit) if tag not in used]
    few = sum(_noun(tag) is not None for tag in used) < CHARACTER_TAGS
    if few or not any(_noun(tag) in BODY for tag in used):
        used += shared
    if dressed and used:
        # The trigger and the body stay; "navel" or "hood down" belong to the old outfit.
        used = [used[0], *(t for t in used if _keeps(t) or re.search(r"male$", t))]
        # What the maker's pictures always show and the word list leaves out, such as a hair
        # bow; a second kind of hair or eyes would contradict the first.
        known = {_noun(tag) for tag in used}
        used += [t for t in shared if _keeps(t) and (_noun(t) is None or _noun(t) not in known)]
    used = [tag for tag in dict.fromkeys(used) if not _ADULT.search(tag)]
    looks_left = set(missing_looks(prompt, [tag for tag in used if _noun(tag)]))
    return [
        re.sub(r"([()])", r"\\\1", tag)
        for tag in used
        if (tag in looks_left if _noun(tag) else not _has(prompt, tag))
    ]


def replaced_clothes(prompt, groups, outfit="", own_clothes=False):
    """The usual clothes a prompt replaces, for the negative prompt: a character LoRA has
    learned them with the character and paints parts of them over a swimsuit."""
    words = set(_WORDS.findall(", ".join(_tags(prompt))))
    if not own_clothes and not any(word in words for word in OUTFITS):
        return []
    tags = dict.fromkeys(tag for text in [*groups, outfit] for tag in _tags(text))
    clothes = [
        tag for tag in tags if _noun(tag) in CLOTHES and not _keeps(tag) and not _ADULT.search(tag)
    ]
    return [re.sub(r"([()])", r"\\\1", t) for t in clothes if not words & set(_WORDS.findall(t))]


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


def tag_blocks(description):
    """The tag lists a page shows as code, with the heading above each:
    [{heading, words, section}]; section is the last version-like heading."""
    html = str(description or "")[:200000]
    found, heading, above = [], "", ""
    for match in re.finditer(r"(?is)<pre\b.*?</pre>|<(h\d|p|li)\b[^>]*>(.*?)</\1>", html):
        if match[1] is None:
            for line in page_text(match[0]).split("\n"):
                tags = [tag.strip() for tag in line.split(",") if tag.strip()]
                if len(tags) >= 2 and not re.match(r"(?i)[\w ]{2,20}:\s", line):
                    label = heading.strip(" :.")
                    found.append({"heading": label, "words": ", ".join(tags), "section": above})
            continue
        text = " ".join(page_text(match[2]).split())
        if match[1].startswith("h"):
            above = text
        if 0 < len(text) <= 80:
            heading = text
    return found[:60]


def _alike(one, two):
    one, two = set(one), set(two)
    return len(one & two) >= 0.8 * max(len(one | two), 1)


def presets(groups, blocks, text=""):
    """Whole looks to choose from: [{label, words}], from the maker's trigger words and the
    tag lists on the page. An outfit without the character gets the character's words."""
    lists = [list(dict.fromkeys(_tags(group))) for group in groups]
    lists = [tags for tags in lists if tags]
    first = lists[0] if lists else []

    def clothes(tags):
        return sum(_noun(tag) in CLOTHES for tag in tags)

    joined = []
    for block in blocks:
        tags = list(dict.fromkeys(_tags(block["words"])))
        last = joined[-1] if joined else None
        # The character and its clothes in two lists under one heading are one look.
        if (
            last
            and last["heading"] == block["heading"]
            and clothes(last["tags"]) < 3 <= clothes(tags)
            and last["tags"][0] not in tags
        ):
            last["tags"] += [tag for tag in tags if tag not in last["tags"]]
        else:
            joined.append({"heading": block["heading"], "tags": tags})
    found = []
    for heading, tags in [*((b["heading"], b["tags"]) for b in joined), *(("", t) for t in lists)]:
        if clothes(tags) < 3:
            continue
        if first and first is not tags and clothes(first) < 3 and first[0] not in tags:
            tags = [*first, *(tag for tag in tags if tag not in first)]
        if not any(_alike(tags, known["tags"]) for known in found):
            found.append({"label": _look_name(tags, heading, text), "tags": tags})
    if len(found) > 1:
        # A bare trigger ("r1dr2s", "1girl") says nothing: the clothes only this look has.
        worn_in = Counter(tag for item in found for tag in set(item["tags"]))
        for item in found:
            worn = [t for t in item["tags"] if _noun(t) in CLOTHES and worn_in[t] < len(found)]
            # What no other look has first, a dress before a hairclip.
            worn.sort(key=lambda tag: (worn_in[tag] > 1, _noun(tag) not in GARMENTS))
            if item["label"] == item["tags"][0][:60] and worn:
                item["label"] = ", ".join(worn[:3])[:60]
    names = Counter(item["label"] for item in found)
    seen = Counter()
    result = []
    for item in found[:40]:
        label = item["label"]
        if names[label] > 1:
            seen[label] += 1
            label = f"{label} {seen[label]}"
        result.append({"label": label, "words": ", ".join(item["tags"])})
    return result


def _look_name(tags, heading, text):
    """ "night shift nurse" of "mirela (night shift nurse)", else what the page says the
    list is for, else its heading, else its trigger."""
    lead = tags[0].split("(")[0].strip()
    for tag in reversed(tags):
        if match := re.match(rf"{re.escape(lead)}\s*\((.+)\)$", tag):
            return match[1][:60]
    start = text.lower().find(tags[0])
    while start >= 0:
        said = re.search(r"[\"”]\s*for\s+(.{3,90}?)(?:\.\s|\.$|\n|$)", text[start : start + 1500])
        between = text[start : start + said.start()] if said else ""
        if said and "Add " not in between:
            return re.sub(r"(?i)^(her|his|the)\s+", "", said[1]).strip(" .")[:60]
        start = text.lower().find(tags[0], start + 1)
    return (heading or tags[0])[:60]


def extras(blocks, looks_found):
    """Short lists a page offers besides the looks, such as "Optional: holding sword"."""
    known = [set(_tags(item["words"])) for item in looks_found]
    return [
        {"label": block["heading"][:60], "words": block["words"]}
        for block in blocks
        if (tags := set(_tags(block["words"])))
        and len(tags) <= 12
        and not any(tags <= look for look in known)
    ][:12]


def strength(text):
    """The strength a text recommends (the middle of a range): the only one, or the one it
    repeats while others appear once (a version for another base model). Else None."""
    values = Counter()
    # The same LoRA converted for another base model has its own strength.
    plain = re.sub(r"(?is)\bremapped\b.{0,200}?weight[^).]*\d(?:\.\d+)?[^\d]", " ", text)
    if plain != text and (value := strength(plain)):
        return value
    # "0.8-1.0 strength" as well as "strength: 0.8-1.0".
    text = re.sub(
        r"(?i)(\d\.\d+(?:\s*[-~–]\s*\d\.\d+)?)\s*(?:lora\s*)?(?:strength|weight)\b(?!\s*:)",
        r"strength \1;",
        text,
    )
    pattern = r"(?i)\b(?:strength|weight)s?\s*[:=]?\s*(\d(?:\.\d+)?)(?:\s*[-~–]\s*(\d(?:\.\d+)?))?"
    for low, high in re.findall(pattern, text):
        value = (float(low) + float(high or low)) / 2
        if 0 < value <= 2:
            values[round(value * 20) / 20] += 1
    ranked = values.most_common(2)
    if len(ranked) == 2 and ranked[0][1] < 2 * ranked[1][1]:
        return None
    return ranked[0][0] if ranked else None


def maker_words(models, name, groups):
    """(looks, outfit) for automatic_words() from the maker's pictures and page. The outfit
    is given when the trigger words name no clothes. Only a page read before counts
    (choosing a LoRA reads it): a picture never waits for the network."""

    def dressed(words, least):
        return sum(_noun(tag) in CLOTHES for tag in _tags(words)) >= least

    found = notes(models, name, fetch=False)
    if any(dressed(group, 3) for group in groups):
        return found["looks"], ""
    options = [item["words"] for item in found["presets"]]
    options += [item["words"] for item in found["extras"] if dressed(item["words"], 2)]
    return found["looks"], options[0] if options else ""


def _page(models, name, metadata, fetch=True):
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
        if page.get("id") == model_id and page.get("format") == PAGE_FORMAT:
            return page
    except (OSError, ValueError, AttributeError):
        pass
    if models.offline or not fetch:
        return {}
    from ruinedfooocus.features.models.model_sources import civitai_metadata

    try:
        model = civitai_metadata(f"models/{model_id}")
        page = {
            "id": model_id,
            "read": int(time.time()),
            "format": PAGE_FORMAT,
            "description": page_text(model.get("description")),
            "blocks": tag_blocks(model.get("description")),
            "versions": [str(v.get("name") or "") for v in model.get("modelVersions") or ()],
        }
        save_json(record, page)
    except Exception:  # No connection or a removed page: the examples still help.
        return {}
    return page


# In most pictures of every character: these say nothing about one LoRA.
COMMON = set(
    "1girl,1boy,solo,looking at viewer,simple background,white background,smile,blush,"
    "open mouth,closed mouth,upper body,full body,cowboy shot,portrait,close-up,standing,"
    "sitting,anime coloring,anime screenshot,fake screenshot,parody,highres,absurdres,"
    "masterpiece,best quality,safe,sensitive,breasts,small breasts,medium breasts,"
    "large breasts,cleavage,navel,thighs".split(",")
)


def _tag_counts(path):
    """How often each tag stands beside a LoRA's training pictures, from its own file."""
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    try:
        header = cached_safetensors_header(path).get("__metadata__") or {}
        folders = json.loads(header.get("ss_tag_frequency") or "{}").values()
        counts = Counter()
        for folder in folders:
            for tag, count in folder.items():
                counts[" ".join(tag.split()).lower()] += int(count)
    except (OSError, ValueError, TypeError, AttributeError):
        return Counter()
    return counts


def trained_clothes(path):
    """What a LoRA's character wears in at least a sixth of its training pictures. The maker's
    word list often is the name alone, and then nobody knows what to leave out."""
    counts = _tag_counts(path)
    most = max(counts.values(), default=0)
    return [
        tag
        for tag, count in counts.most_common(200)
        if count * 6 >= most and _noun(tag) in CLOTHES and not _keeps(tag) and len(tag) <= 40
    ][:20]


def trained_tags(path):
    """The tags most of a LoRA's training pictures share: for one whose maker names no
    words."""
    counts = _tag_counts(path)
    if not counts:
        return []
    most = max(counts.values())
    return [
        tag
        for tag, count in counts.most_common(60)
        if count >= 0.4 * most and tag not in COMMON and 0 < len(tag) <= 40
    ][:8]


def notes(models, name, fetch=True):
    from ruinedfooocus.features.models.selection import clean_trigger_words

    path = models.get_file("loras", name)
    metadata = (models.get_models_by_path("loras", path, fetch=False) if path else None) or {}
    page = _page(models, name, metadata, fetch)
    version = str(metadata.get("name") or "")
    versions = page.get("versions") or ()
    text = page.get("description") or ""
    own = own_section(text, version, versions)
    about = page_text(metadata.get("description"))
    others = [name.lower() for name in versions if name and name != version]
    blocks = [
        block
        for block in [*(page.get("blocks") or ()), *tag_blocks(metadata.get("description"))]
        if not any(name in block["section"].lower() for name in others)
        or version.lower() in block["section"].lower()
    ]
    groups = clean_trigger_words(metadata.get("trainedWords"))
    seen = looks(metadata) or described_looks(f"{own}\n{about}")
    found = presets(groups, blocks, f"{own}\n{about}")
    more = extras(blocks, found)
    named = bool(groups or seen or found or more)
    return {
        "name": name,
        "looks": seen,
        # Without words from the maker: what the file tells, and whether
        # there is a page that could name any.
        "trained": [] if named or path is None else trained_tags(path),
        "unknown": not named and not metadata.get("modelId"),
        # What tells two LoRAs of one character: its body, not its clothes.
        "identity": [
            tag
            for tag in dict.fromkeys([*_tags(", ".join(map(str, groups))), *seen])
            if _noun(tag) in BODY
        ],
        "presets": found,
        "extras": more,
        "strength": strength(about) or strength(own),
        "text": "\n".join(part for part in (text, about) if part),
    }
