"""Prompt styles, wildcards, One Button Prompt, variations, rewrite, and captioning routes."""

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from ruinedfooocus.server.auth import require_auth, require_owner_mode
from ruinedfooocus.server.schemas import (
    CaptionRequest,
    OneButtonRequest,
    QwenRewriteRequest,
    RewriteRequest,
    StyleTextRequest,
    VariationsRequest,
)

router = APIRouter(prefix="/api/v1/prompting", tags=["prompting"])


@router.get("/styles", dependencies=[Depends(require_auth)])
def get_styles():
    from ruinedfooocus.features.prompting.sdxl_styles import load_styles
    from ruinedfooocus.features.prompting.style_catalog import style_label, style_preview_url

    items = []
    for name in load_styles():
        category = "General"
        if ": " in name:
            category = name.split(": ", 1)[0]
        items.append(
            {
                "name": name,
                "label": style_label(name),
                "category": category,
                "preview_url": style_preview_url(name),
            }
        )
    return {"styles": items}


@router.post("/styles/preview", dependencies=[Depends(require_auth)])
def preview_styles(payload: StyleTextRequest):
    from ruinedfooocus.features.prompting.sdxl_styles import apply_style

    prompt = payload.prompt
    negative = payload.negative_prompt
    for style in payload.styles:
        prompt, negative = apply_style(style, prompt, negative, [])
    return {"prompt": prompt, "negative_prompt": negative}


@router.post("/styles/bake", dependencies=[Depends(require_auth)])
def bake_styles(payload: StyleTextRequest):
    return preview_styles(payload)


_WILDCARD_WORD_MAP = {
    "cardname": "Card name",
    "charactertype": "Character type",
    "episodetitle": "Episode title",
    "eyecolor": "Eye color",
    "fashiondesigner": "Fashion designer",
    "haircolor": "Hair color",
    "hairstyle": "Hair style",
    "poemline": "Poem line",
    "songline": "Song line",
    "celeb_name": "Celebrity name",
    "element_types": "Element types",
}


def _describe_wildcard(stem: str, file_path: Path | None):
    from ruinedfooocus.features.prompting.wildcards import wildcard_choices

    lower = stem.lower()
    if lower.startswith("cp_"):
        group = "Character"
        raw = stem[3:]
        if raw.lower() == "character_full":
            label = "Full character"
        else:
            label = raw.replace("_", " ").replace("-", " ").strip().capitalize()
    elif lower.startswith("lovecraft_"):
        group = "Lovecraft"
        raw = stem[len("lovecraft_") :]
        label = raw.replace("_", " ").replace("-", " ").strip().capitalize()
    else:
        parent = file_path.parent.name.lower() if file_path else ""
        group = (
            parent.replace("_", " ").replace("-", " ").title()
            if parent and parent not in ("wildcards", "wildcards_official")
            else "General"
        )
        label = _WILDCARD_WORD_MAP.get(
            lower, stem.replace("_", " ").replace("-", " ").strip().capitalize()
        )
    entries = []
    if file_path is not None:
        try:
            entries = [choice for choice in wildcard_choices(file_path) if choice]
        except Exception:
            entries = []
    return {
        "path": str(file_path) if file_path is not None else stem,
        "name": stem,
        "token": f"__{stem}__",
        "label": label or stem,
        "group": group,
        "count": len(entries),
        "samples": entries[:3],
    }


@router.get("/wildcards", dependencies=[Depends(require_owner_mode)])
def get_wildcards():
    from ruinedfooocus.core.util import get_wildcard_files
    from ruinedfooocus.features.prompting.wildcards import wildcard_files

    files = get_wildcard_files()
    by_stem = wildcard_files()
    return {
        "wildcards": [str(f) for f in files],
        "items": [_describe_wildcard(str(stem), by_stem.get(str(stem))) for stem in files],
    }


@router.get("/presets", dependencies=[Depends(require_owner_mode)])
def get_prompting_presets():
    from ruinedfooocus.features.prompting.one_button.one_button_presets import OneButtonPresets
    from ruinedfooocus.features.prompting.presets import rewrite_presets

    obp = OneButtonPresets()
    return {
        "one_button_presets": [obp.RANDOM_PRESET_OBP, *obp.opb_presets, obp.CUSTOM_OBP],
        "rewrite_presets": [{"name": name, "path": path} for name, path in rewrite_presets()],
    }


@router.get("/one-button/options", dependencies=[Depends(require_auth)])
def one_button_options():
    from ruinedfooocus.features.prompting.one_button.choices import options

    return options()


@router.post("/one-button", dependencies=[Depends(require_owner_mode)])
def generate_one_button_prompt(payload: OneButtonRequest):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.prompting.one_button.build_dynamic_prompt import (
        build_dynamic_prompt,
    )
    from ruinedfooocus.features.prompting.one_button.one_button_presets import OneButtonPresets
    from ruinedfooocus.features.prompting.one_button.prompt_formats import (
        AUTO,
        engine_mode,
        finalize,
        format_for,
    )

    presets = OneButtonPresets()
    preset = presets.get_obp_preset(payload.preset)
    # A named preset applies its own values inside the generator; a changed option
    # therefore builds as Custom on top of the preset's values, as the options panel did.
    option_fields = set(OneButtonRequest.model_fields) - {
        "preset",
        "subject",
        "checkpoint",
        "model_type",
        "prompt_enhance",
    }
    changed = any(getattr(payload, field) is not None for field in option_fields)
    builder_preset = presets.CUSTOM_OBP if changed else payload.preset

    def value(field, key):
        given = getattr(payload, field)
        return preset.get(key) if given is None else given

    fmt = format_for(payload.model_type or AUTO, payload.checkpoint)
    enhance = payload.prompt_enhance or shared.settings.default_settings.get(
        "OBP_promptenhance", "none"
    )
    prompt = build_dynamic_prompt(
        value("insanity_level", "insanitylevel"),
        value("subject_type", "subject"),
        value("artist", "artist"),
        value("image_type", "imagetype"),
        False,
        value("antistring", "antistring"),
        value("prefix", "prefixprompt"),
        value("suffix", "suffixprompt"),
        1,
        "comma",
        value("given_subject", "givensubject"),
        value("smart_subject", "smartsubject"),
        value("given_type_of_image", "giventypeofimage"),
        value("image_mode_chance", "imagemodechance"),
        value("gender", "chosengender"),
        value("subtype_object", "chosensubjectsubtypeobject"),
        value("subtype_humanoid", "chosensubjectsubtypehumanoid"),
        value("subtype_concept", "chosensubjectsubtypeconcept"),
        False,
        False,
        -1,
        value("given_outfit", "givenoutfit"),
        False,
        engine_mode(fmt),
        builder_preset,
        enhance,
        subject_override=payload.subject.strip() or None,
    )
    return {"prompt": finalize(prompt, fmt)}


@router.post("/variations", dependencies=[Depends(require_owner_mode)])
def generate_prompt_variations(payload: VariationsRequest):
    """Variants that keep the prompt's syntax; batch_prompt makes one image per variant."""
    from ruinedfooocus.features.prompting.evolve import prompt_variants
    from ruinedfooocus.features.prompting.prompt_batches import join_prompt_batch
    from ruinedfooocus.features.prompting.token_variation import cached_tokenizer

    mode = {"words": "Words", "tokens": "Tokens", "one_button": "One Button"}.get(payload.mode)
    if mode is None:
        raise HTTPException(400, "Choose words, tokens or one_button variation.")
    tokenizer = None
    if mode == "Tokens":
        if not payload.checkpoint:
            raise HTTPException(400, "Select a checkpoint for token variations.")
        tokenizer = cached_tokenizer(payload.checkpoint)
    try:
        variants = prompt_variants(
            payload.prompt, mode, payload.strength, payload.count + 1, tokenizer=tokenizer
        )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    return {"candidates": variants[1:], "batch_prompt": join_prompt_batch(variants)}


@router.post("/rewrite", dependencies=[Depends(require_owner_mode)])
def rewrite_prompt(payload: RewriteRequest):
    from ruinedfooocus.features.prompting.prompt_rewrite import rewrite

    try:
        return {"prompt": rewrite(payload.prompt, payload.preset)}
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@router.post("/qwen-rewrite", dependencies=[Depends(require_owner_mode)])
def qwen_rewrite(payload: QwenRewriteRequest):
    """Rewrite for Qwen Image 2.1 (the first use downloads its 9.47 GB rewriter)."""
    from PIL import Image

    from ruinedfooocus.features.prompting.qwen_image21_enhancement import (
        reference_images,
        rewrite_prompt,
    )

    try:
        images = []
        for raw in payload.image_paths:
            path = Path(raw).expanduser().resolve()
            if not path.is_file():
                raise ValueError(f"Reference image not found: {path.name}")
            with Image.open(path) as image:
                images.append(image.copy())
        references = reference_images(images[0], images[1:]) if images else ()
        result = rewrite_prompt(payload.prompt, references, max_tokens=payload.max_tokens)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(500, str(error)) from error
    return {
        "prompt": result.prompt,
        "aspect_ratio": result.ratio,
        "follow_reference": result.follow_reference,
    }


@router.post("/caption", dependencies=[Depends(require_owner_mode)])
def caption_image(payload: CaptionRequest):
    import base64
    import ruinedfooocus.app.api_runtime as api_runtime
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.prompting.image_to_prompt import (
        clean_prompt_output,
        resolve_vision_model,
        vlm_messages,
    )

    img_path = Path(payload.image_path).expanduser().resolve()
    if not img_path.is_file():
        raise HTTPException(404, "Source image not found.")
    import mimetypes

    raw_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    mime = mimetypes.guess_type(img_path.name)[0] or "image/png"
    image_part = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{raw_b64}"}}
    messages = vlm_messages(
        image_part, style=payload.style, extra_instructions=payload.extra_instructions
    )

    model_name = resolve_vision_model(manager=shared.path_manager)
    if not model_name:
        raise HTTPException(400, "No compatible local vision model is installed.")
    # Model IDs name the file, not its full path.
    model_id, selected = api_runtime.resolve_model(f"vision/{Path(model_name).name}", "vision")
    job = api_runtime.chat({"model": model_id, "messages": messages, "max_tokens": 384}, selected)
    res = api_runtime.wait_for_result(job, timeout=300)
    text = (res.get("choices") or [{}])[0].get("message", {}).get("content", "")
    return {"caption": clean_prompt_output(text, style=payload.style)}
