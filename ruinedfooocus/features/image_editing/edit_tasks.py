"""Which installed models the Editor's simple start suggests."""

import re

# Instruction editors that keep a picture's text and faces, quickest good one first.
QUICK = ("klein", "mage_flow", "mage-flow", "qwen_image_edit", "qwen-image-edit")
# Draw a picture anew at up to 16 megapixels: minutes, but sharp down to the letters.
THOROUGH = ("minimax_h3_image", "minimax-h3-image")


# A base model is made for training on: it needs many times the steps of its quick sibling.
_BASE = re.compile(r"(?<![a-z])base(?![a-z])", re.I)


def is_base(name):
    """Whether a file name says that this is the undistilled model, by its own words."""
    return bool(_BASE.search(name))


def _first(models, words):
    ordered = sorted(models, key=is_base)  # Stable: otherwise in the order given.
    return next((name for word in words for name in ordered if word in name.lower()), None)


def suggested_models(models):
    """{"quick", "best"}: file names among ``models`` ([(name, kind)], cheapest first), or None.

    A model that only borrows a picture's style is never suggested: it redraws everything."""
    names = [name for name, kind in models if "instruction" in kind]
    best = _first(names, THOROUGH)
    quick = _first(names, QUICK) or next((name for name in names if name != best), None)
    return {"quick": quick or best, "best": best or quick}


GB = 1024**3
# What someone without a fitting model is offered: the workflow, the files it needs with their
# sizes in GB (the model first), and the licence, which the page shows before the download.
# "small": smaller files that stand in for these, for a card that does not hold the full ones.
STARTERS = {
    "anime": {
        "name": "Anima",
        "template": "image_anima_base_v1",
        "files": {
            "anima-base-v1.0.safetensors": 3.9,
            "qwen_3_06b_base.safetensors": 1.1,
            "qwen_image_vae.safetensors": 0.2,
        },
        "license": "CircleStone Labs Non-Commercial License",
        "license_url": "https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md",
        "small": {
            "anima-base-v1.0.safetensors": {
                "repository": "Bedovyy/Anima-INT8",
                "path": "anima-base-v1.0-int8convrot.safetensors",
                "gb": 2.5,
            },
        },
    },
    "quick": {
        "name": "FLUX.2 Klein 4B",
        "template": "image_flux2_klein_text_to_image",
        "files": {
            "flux-2-klein-4b.safetensors": 7.2,
            "qwen_3_4b.safetensors": 7.5,
            "flux2-vae.safetensors": 0.3,
        },
        "license": "Apache 2.0",
        "license_url": "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B",
        "small": {
            "flux-2-klein-4b.safetensors": {
                "repository": "black-forest-labs/FLUX.2-klein-4b-fp8",
                "path": "flux-2-klein-4b-fp8.safetensors",
                "gb": 3.8,
            },
            "qwen_3_4b.safetensors": {
                "repository": "martin-rizzo/Qwen3-4B-INT8-ConvRot-ComfyUI",
                "path": "qwen3-4b_int8_convrot_fp16emixed.safetensors",
                "gb": 4.1,
            },
        },
    },
}


def starter_files(purpose, required, small=False):
    """The files of ``required`` ([{"name", "folder", ...}]) this starter runs with, the model
    first, with their sizes. ``small``: with its smaller files, where it has them."""
    starter, given = STARTERS[purpose], {item["name"]: item for item in required}
    files = []
    for name, size in starter["files"].items():
        if (item := given.get(name)) is None:
            continue
        if small and (other := starter.get("small", {}).get(name)):
            size = other["gb"]
            item = {
                **item,
                "name": other["path"].rsplit("/", 1)[-1],
                "repository": other["repository"],
                "path": other["path"],
                "revision": "main",
                "bytes": None,
            }
            item.pop("url", None)
        files.append({**item, "bytes": item.get("bytes") or int(size * GB)})
    return files
