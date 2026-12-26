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


# What a new picture should be, and the model files that do it best, first choice first.
MADE_FOR = {
    "text": (*THOROUGH, "ideogram", "qwen_image_2", "qwen-image-2"),
    "photo": ("krea2_turbo", "krea2", "krea-2", "z_image", "z-image", "flux"),
    "anime": ("anima-base", "anima", "illustrious", "noobai", "pony"),
    "quick": ("klein", "z_image_turbo", "z-image-turbo", "schnell", "turbo"),
}


def models_by_purpose(models):
    """{"text", "photo", "anime", "quick"}: the installed model for each, where there is one.
    ``models``: [(name, family)] of models that draw from a prompt."""
    found = {}
    for purpose, words in MADE_FOR.items():
        named = [(f"{name} {family}".lower(), name) for name, family in models]
        name = next((name for word in words for text, name in named if word in text), None)
        if name:
            found[purpose] = name
    return found


GB = 1024**3
# What someone without a fitting model is offered: the workflow, the files it needs with their
# sizes in GB (the model first), and the licence, which the page shows before the download.
STARTERS = {
    "text": {
        "name": "MiniMax H3 Image",
        "template": "image_minimax_h3_image_t2i",
        "files": {
            "minimax_h3_image_pruned_int8_convrot.safetensors": 19.5,
            "qwen3vl_32b_minimax_h3_int8_convrot.safetensors": 25.3,
            "minimax_h3_image_vae_fp16.safetensors": 1.1,
        },
        "license": "MiniMax H3 Image Community License",
        "license_url": "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE",
    },
    "photo": {
        "name": "Krea 2 Turbo",
        "template": "image_krea2_turbo_t2i_int8",
        "files": {
            "krea2_turbo_int8_convrot.safetensors": 12.6,
            "qwen3vl_4b_fp8_scaled.safetensors": 4.9,
            "qwen_image_vae.safetensors": 0.2,
        },
        "license": "Krea 2 Community License",
        "license_url": "https://huggingface.co/krea/Krea-2-Turbo/blob/main/LICENSE.pdf",
    },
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
    },
}


def starter_files(purpose, required, installed):
    """The files of ``required`` ([{"name", "folder", ...}]) this starter still needs, with
    their sizes. ``installed``: tells whether one of them is on disk already."""
    sizes = STARTERS[purpose]["files"]
    return [
        {**item, "bytes": item.get("bytes") or int(sizes[item["name"]] * GB)}
        for item in required
        if item["name"] in sizes and not installed(item)
    ]
