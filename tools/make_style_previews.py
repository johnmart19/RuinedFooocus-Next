"""Make the style cards' pictures with a running RuinedFooocus.

    python tools/make_style_previews.py --url http://127.0.0.1:7860 [--token T] [--only NAME ...]

Each line of tools/data/style_previews.txt names a style, the model that draws it best and what the
picture shows. The app adds the style's own prompt, so a card shows what the style really
does. Pictures land in resources/assets/style_previews; --out writes them elsewhere first.
"""

import argparse
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SUBJECTS = ROOT / "tools" / "data" / "style_previews.txt"
PREVIEWS = ROOT / "ruinedfooocus" / "resources" / "assets" / "style_previews"
CARD = (384, 288)  # The cards are 4:3.
BAD_ANATOMY = (
    "bad anatomy, bad hands, missing fingers, extra fingers, extra digits, extra limbs, deformed"
)
NO_MARKS = "watermark, signature, artist name, web address, censor, nsfw"


@dataclass(frozen=True)
class Model:
    """A model with the settings and prompt words its publisher recommends."""

    file: str
    size: tuple[int, int]
    before: str = ""
    negative: str = f"{BAD_ANATOMY}, misspelled text, {NO_MARKS}"
    sampling: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)


MODELS = {
    # About 1 megapixel and short prompts: larger sizes break anatomy and small details.
    "A": Model(
        "anima-base-v1.0.safetensors",
        (1152, 864),
        negative=f"worst quality, low quality, text, logo, {BAD_ANATOMY}, creepy, {NO_MARKS}",
        sampling={"steps": 30, "cfg": 4, "sampler_name": "euler", "scheduler": "simple"},
    ),
    # Distilled: 4 steps without guidance, which RF sets for it.
    "F": Model("flux-2-klein-9b-kv-fp8.safetensors", (1408, 1056)),
    # 12 steps; crisp lettering from 2 megapixels up.
    "I": Model("ideogram_4.6_int8_convrot.safetensors", (1664, 1248)),
    # 8 steps, about 1 megapixel. Its workflow rewrites the prompt with a language model first: the
    # card would show those words instead of the style's.
    "K": Model(
        "krea2_turbo_fp8_scaled.safetensors",
        (1152, 864),
        options={"image_krea2_turbo_t2i": {"value_1": False}},
    ),
    # Short tags at 1 megapixel, without quality tags: they pull every style to one look.
    "N": Model(
        "NovaAnimeAMV8029B.safetensors",
        (1024, 768),
        negative=f"text, logo, {BAD_ANATOMY}, creepy, {NO_MARKS}",
        sampling={"steps": 30, "cfg": 4, "sampler_name": "euler", "scheduler": "simple"},
    ),
    # 15-30 steps, Euler a, CFG 5-7, larger than 1024x1024.
    "W": Model(
        "WAI-Illustrious-17.safetensors",
        (1344, 1008),
        "masterpiece, best quality, amazing quality, general, ",
        f"bad quality, worst quality, worst detail, sketch, {BAD_ANATOMY}, {NO_MARKS}",
        {"steps": 28, "cfg": 6, "sampler_name": "euler_ancestral", "scheduler": "normal"},
    ),
}


def subjects():
    """[(style, model letter, subject)], one model after the other so each loads once.
    A style with several letters is drawn by each of them, for --candidates."""
    rows = []
    for line in SUBJECTS.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            style, model, subject = (part.strip() for part in line.split("|", 2))
            rows.extend((style, letter, subject) for letter in model)
    return sorted(rows, key=lambda row: row[1])


def save_card(source, target):
    from PIL import Image

    with Image.open(source) as image:
        card = image.convert("RGB")
        width = min(card.width, card.height * CARD[0] // CARD[1])
        height = width * CARD[1] // CARD[0]
        left, top = (card.width - width) // 2, (card.height - height) // 2
        card = card.crop((left, top, left + width, top + height)).resize(CARD, Image.LANCZOS)
    buffer = io.BytesIO()
    card.save(buffer, "WEBP", quality=82, method=6)
    target.write_bytes(buffer.getvalue())


def main():
    from ruinedfooocus.features.prompting.style_catalog import style_preview_slug

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--token", default="")
    parser.add_argument("--out", type=Path, default=PREVIEWS)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--only", nargs="*", help="style names; all when left out")
    parser.add_argument("--letters", help="only these models, such as FK")
    parser.add_argument("--skip", nargs="*", default=[], help="style names to leave out")
    parser.add_argument("--missing", action="store_true", help="keep the pictures already in --out")
    parser.add_argument("--originals", type=Path, help="also keep the full-size pictures here")
    parser.add_argument(
        "--candidates",
        type=int,
        default=1,
        help="pictures per style, with the next seeds; pick one with --keep",
    )
    parser.add_argument(
        "--keep",
        nargs="*",
        help="STYLE_SLUG:F7 ... make cards from these originals (model letter, seed), then stop",
    )
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)

    if options.keep:
        for choice in options.keep:
            slug, picked = choice.rsplit(":", 1)
            source = next(options.originals.glob(f"{slug}__{picked}.*"))
            save_card(source, options.out / f"{slug}.webp")
        return

    def call(path, body=None):
        request = urllib.request.Request(
            f"{options.url}/api/v1/generation/jobs{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-RF-Token": options.token},
        )
        with urllib.request.urlopen(request, timeout=120) as reply:
            return json.load(reply)

    def target(style):
        return options.out / f"{style_preview_slug(style)}.webp"

    rows = [
        row
        for row in subjects()
        if (not options.only or row[0] in options.only)
        and row[0] not in options.skip
        and (not options.letters or row[1] in options.letters)
    ]
    if options.missing:
        rows = [row for row in rows if not target(row[0]).is_file()]
    seeds = range(options.seed, options.seed + options.candidates)
    rows = [(*row, seed) for row in rows for seed in seeds]
    if options.missing and options.originals:  # Go on after a stop.
        rows = [
            row
            for row in rows
            if not list(options.originals.glob(f"{style_preview_slug(row[0])}__{row[1]}{row[3]}.*"))
        ]
    for index, (style, letter, subject, seed) in enumerate(rows, 1):
        model = MODELS[letter]
        started = time.monotonic()
        job = call(
            "",
            {
                "checkpoint": model.file,
                "prompt": model.before + subject,
                "negative_prompt": model.negative,
                "styles": [style],
                "seed": seed,
                "random_seed": False,
                "width": model.size[0],
                "height": model.size[1],
                "comfy_template_options": model.options,
                "performance": "Own settings" if model.sampling else "Model Defaults",
                **model.sampling,
            },
        )["job_id"]
        while True:
            state = call(f"/{job}")
            state = state.get("job", state)
            if state["status"] in ("completed", "failed", "cancelled", "error"):
                break
            time.sleep(0.5)
        images = state.get("images") or []
        if images:
            if options.candidates == 1:
                save_card(images[0]["path"], target(style))
            # The full picture, to look for extra limbs and garbled text a card hides.
            if options.originals:
                options.originals.mkdir(parents=True, exist_ok=True)
                suffix = Path(images[0]["path"]).suffix
                name = f"{style_preview_slug(style)}__{letter}{seed}{suffix}"
                shutil.copy2(images[0]["path"], options.originals / name)
        took = time.monotonic() - started
        print(
            f"{index}/{len(rows)} {style} {letter}{seed}: {state['status']} {took:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
