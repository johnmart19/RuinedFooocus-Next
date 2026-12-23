"""Which installed models the Editor's simple start suggests."""

# Instruction editors that keep a picture's text and faces, quickest good one first.
QUICK = ("klein", "mage_flow", "mage-flow", "qwen_image_edit", "qwen-image-edit")
# Draw a picture anew at up to 16 megapixels: minutes, but sharp down to the letters.
THOROUGH = ("minimax_h3_image", "minimax-h3-image")


def _first(models, words):
    return next((name for word in words for name in models if word in name.lower()), None)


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
