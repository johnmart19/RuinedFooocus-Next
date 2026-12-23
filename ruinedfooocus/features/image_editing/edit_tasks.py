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
