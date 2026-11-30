"""Character-aware Danbooru tagging for anime images (PixAI tagger v0.9, ONNX on CPU).

Anime checkpoints are trained on Danbooru tags, so a tagger that names the
character and series ("virtuosa_(arknights)", "arknights") and the exact
appearance tags prompts them far better than a general captioner's prose.
The ONNX export runs with the CPU execution provider on Windows, WSL and Linux.
"""

from dataclasses import dataclass, field
from functools import lru_cache
import csv
import json
import os

import numpy as np

REPOSITORY = "deepghs/pixai-tagger-v0.9-onnx"
# Pinned revision; model.onnx SHA-256 a8d479098b5e23f253543c93df42391736abbb77c21c2efd3a513b9cda7b3657.
REVISION = "d8cf666911a2c3d10d586d7823259192313c7eb7"
FILES = ("model.onnx", "selected_tags.csv", "thresholds.csv")
INPUT_SIZE = 448
GENERAL, CHARACTER = "0", "4"
# Tags that set the subject count lead an anime prompt, before names.
COUNT_TAGS = (
    "1girl", "2girls", "3girls", "4girls", "5girls", "6+girls", "multiple_girls",
    "1boy", "2boys", "3boys", "4boys", "5boys", "6+boys", "multiple_boys",
    "1other", "2others", "3others", "multiple_others", "solo", "solo_focus", "no_humans",
)  # fmt: skip
# Emoticon tags keep their underscores, which are part of the face.
_EMOTICONS = {"^_^", "^_^;", ">_<", "o_o", "0_0", "(o)_(o)", "+_+", "=_=", "<o>_<o>", "|_|", "u_u", "x_x", "._.", "@_@", "-_-", "t_t"}  # fmt: skip


@dataclass
class TagResult:
    characters: list = field(default_factory=list)  # (tag, score, series list)
    general: list = field(default_factory=list)  # (tag, score), best first

    @property
    def series(self):
        seen = []
        for _, _, names in self.characters:
            for name in names:
                if name not in seen:
                    seen.append(name)
        return seen


def _offline():
    from ruinedfooocus.app.arguments import args

    return bool(getattr(args, "offline", False)) or os.environ.get("RF_OFFLINE") == "1"


@lru_cache(maxsize=1)
def tagger_model():
    """Download once through the Hugging Face cache, like the other caption models."""
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    local = _offline()
    try:
        paths = {
            name: hf_hub_download(REPOSITORY, name, revision=REVISION, local_files_only=local)
            for name in FILES
        }
    except Exception as error:
        if local:
            raise RuntimeError(
                "The anime tagger is not downloaded yet. Start once without --offline "
                "to download it, or choose another image description engine."
            ) from error
        raise
    with open(paths["selected_tags.csv"], encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with open(paths["thresholds.csv"], encoding="utf-8", newline="") as handle:
        thresholds = {row["category"]: float(row["threshold"]) for row in csv.DictReader(handle)}
    session = ort.InferenceSession(paths["model.onnx"], providers=["CPUExecutionProvider"])
    output = next(
        (o.name for o in session.get_outputs() if o.name == "prediction"),
        session.get_outputs()[-1].name,
    )
    return session, output, rows, thresholds


def _pixels(image):
    from PIL import Image

    image = image.convert("RGBA")
    canvas = Image.new("RGBA", image.size, (255, 255, 255, 255))
    canvas.alpha_composite(image)
    rgb = canvas.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    array = (np.asarray(rgb, dtype=np.float32) / 255.0 - 0.5) / 0.5
    return array.transpose(2, 0, 1)[None]


def tag_image(image, *, general_threshold=None, character_threshold=None):
    session, output, rows, thresholds = tagger_model()
    scores = session.run([output], {session.get_inputs()[0].name: _pixels(image)})[0][0]
    if scores.min() < 0 or scores.max() > 1:
        scores = 1.0 / (1.0 + np.exp(-scores))
    general_cut = thresholds.get(GENERAL, 0.3) if general_threshold is None else general_threshold
    character_cut = (
        thresholds.get(CHARACTER, 0.85) if character_threshold is None else character_threshold
    )
    result = TagResult()
    for row, score in sorted(zip(rows, scores, strict=False), key=lambda item: -float(item[1])):
        score = float(score)
        if row["category"] == CHARACTER and score >= character_cut:
            try:
                series = [str(name) for name in json.loads(row.get("ips") or "[]")]
            except ValueError:
                series = []
            result.characters.append((row["name"], score, series))
        elif row["category"] == GENERAL and score >= general_cut:
            result.general.append((row["name"], score))
    return result


def prompt_tag(tag):
    """Danbooru tag to prompt text: spaces for underscores, escaped parentheses."""
    if tag in _EMOTICONS or len(tag) <= 3:
        text = tag
    else:
        text = tag.replace("_", " ")
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def display_name(tag):
    """'virtuosa_(arknights)' -> 'Virtuosa (Arknights)' for prose descriptions."""
    words = tag.replace("_", " ").split(" ")
    titled = []
    for word in words:
        lead = len(word) - len(word.lstrip("(\"'"))
        titled.append(word[:lead] + word[lead : lead + 1].upper() + word[lead + 1 :])
    return " ".join(titled)


def format_tags(result, *, max_general=48):
    """Count tags, then characters and their series, then appearance and scene tags."""
    general = [tag for tag, _ in result.general]
    count = [tag for tag in COUNT_TAGS if tag in general]
    rest = [tag for tag in general if tag not in count][: max(0, max_general - len(count))]
    ordered = count + [tag for tag, _, _ in result.characters] + result.series + rest
    seen, tags = set(), []
    for tag in ordered:
        if tag not in seen:
            seen.add(tag)
            tags.append(prompt_tag(tag))
    return ", ".join(tags)


PHOTO_TAGS = ("realistic", "photorealistic", "photo_(medium)")


def looks_anime(result):
    """A recognized character, or a drawn subject the tagger did not call a photo."""
    if result is None:
        return False
    general = {tag for tag, _ in result.general}
    return bool(result.characters) or (
        bool(general & set(COUNT_TAGS)) and not general & set(PHOTO_TAGS)
    )


def vision_hint(result, *, limit=20, min_score=0.5):
    """Instruction for a Vision LLM: who is shown, plus confident visual tags.

    Captioners misname uncommon props (a cello became "a mechanical weapon"), so
    the tagger's confident tags are offered as references the model may verify.
    """
    if result is None:
        return ""
    parts = []
    identity = identity_hint(result)
    if identity:
        parts.append(f"The character shown is {identity}; name them in the prompt.")
    general = {tag for tag, _ in result.general}
    if looks_anime(result) and not general & set(PHOTO_TAGS):
        # Series-specific terms ("originium_arts_(arknights)") read as captions or
        # watermarks in prose; the character name already carries the series.
        series = tuple(f"_({name})" for name in result.series)
        details = [
            tag.replace("_", " ")
            for tag, score in result.general
            if score >= min_score and tag not in COUNT_TAGS and not tag.endswith(series)
        ][:limit]
        if details:
            parts.append(
                "An anime tagger also saw these details (they may be incomplete; trust "
                "the image): " + ", ".join(details) + "."
            )
    return " ".join(parts)


def identity_hint(result):
    """Short natural-language identity for prose engines, or ''."""
    if not result.characters:
        return ""
    names = []
    for tag, _, series in result.characters:
        name = display_name(tag)
        if series and display_name(series[0]).lower() not in name.lower():
            name += f" from {display_name(series[0])}"
        names.append(name)
    return " and ".join(names)
