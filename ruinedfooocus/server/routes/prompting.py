"""Prompt styles, wildcards, One Button Prompt, variations, rewrite, and captioning routes."""

from concurrent.futures import CancelledError
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from ruinedfooocus.server.auth import require_auth, require_owner_mode
from ruinedfooocus.server.schemas import (
    CaptionRequest,
    OneButtonPresetRequest,
    OneButtonRequest,
    QwenRewriteRequest,
    RewriteRequest,
    SongRequest,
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


@router.post("/styles/bake", dependencies=[Depends(require_auth)])
def bake_styles(payload: StyleTextRequest):
    """The prompt and negative prompt with the selected styles written in."""
    from ruinedfooocus.features.prompting.sdxl_styles import apply_style

    # A LoRA's words are known when the picture is made: none are written in here.
    prompt, negative = apply_style(
        list(payload.styles), payload.prompt, payload.negative_prompt, lora_keywords=""
    )
    return {"prompt": prompt, "negative_prompt": negative}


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
    from ruinedfooocus.features.prompting.one_button.random_prompt import random_prompt

    return {"prompt": random_prompt(payload.model_dump(), payload.checkpoint)}


@router.post("/one-button/presets", dependencies=[Depends(require_owner_mode)])
def save_one_button_preset(payload: OneButtonPresetRequest):
    """Save the chosen preset with the changed options as the user's own preset."""
    from ruinedfooocus.features.prompting.one_button.one_button_presets import OneButtonPresets
    from ruinedfooocus.features.prompting.one_button.random_prompt import preset_values

    try:
        OneButtonPresets().save(payload.name, preset_values(payload.options.model_dump()))
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    return one_button_options()


@router.delete("/one-button/presets/{name}", dependencies=[Depends(require_owner_mode)])
def delete_one_button_preset(name: str):
    from ruinedfooocus.features.prompting.one_button.one_button_presets import OneButtonPresets

    if not OneButtonPresets().delete(name):
        raise HTTPException(404, "This is not one of your own presets.")
    return one_button_options()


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


@router.post("/song", dependencies=[Depends(require_owner_mode)])
def improve_song(payload: SongRequest):
    """A song's description or lyrics, improved by the chat model."""
    from ruinedfooocus.features.prompting import song_helper

    from ruinedfooocus.features.chat.llama_models import local_models

    model = next(
        (path for name, path in local_models().items() if payload.model in (path, name)), None
    )
    writer = song_helper.writer_of(payload.checkpoint) if payload.checkpoint else ""
    if payload.part == "notes":  # Without a chat model: moved from the lyrics to the style.
        text, notes = song_helper.move_notes(payload.lyrics, writer)
        return {"text": text, "notes": notes}
    improve = {"style": song_helper.improve_style, "lyrics": song_helper.improve_lyrics}
    try:
        text = improve[payload.part](
            payload.style, payload.lyrics, payload.wish, model, writer=writer
        )
        return {"text": text, "notes": []}
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@router.post("/qwen-rewrite", dependencies=[Depends(require_owner_mode)])
def qwen_rewrite(payload: QwenRewriteRequest):
    """Rewrite for Qwen Image 2.1 (the first use downloads its 9.47 GB rewriter)."""
    from ruinedfooocus.features.prompting.qwen_image21_enhancement import (
        reference_images,
        rewrite_prompt,
    )

    from ruinedfooocus.server.routes.generation import _load_pil

    images = [_load_pil(path) for path in payload.image_paths]
    try:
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


@router.get("/caption-options", dependencies=[Depends(require_owner_mode)])
def caption_options():
    """What Image to prompt can use: engines, prompt styles and installed vision models."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.image_processing.caption_downloads import caption_downloads
    from ruinedfooocus.features.prompting import image_to_prompt as itp, prompt_targets

    models = itp.installed_vision_models()
    costs = caption_downloads(
        configured_cache_root(shared.path_manager) / "popular",
        Path(shared.path_manager.model_paths["cache_path"]) / "clip-interrogator",
        fetch=not shared.models.offline,
    )
    return {
        # What an engine's first use still downloads; the size is null until it is known.
        "downloads": {
            engine: cost["bytes"] for engine, cost in costs.items() if not cost["installed"]
        },
        "engines": [{"value": value, "label": label} for label, value in itp.ENGINE_CHOICES],
        "styles": [{"value": value, "label": label} for label, value in itp.PROMPT_STYLES],
        "targets": [
            {"value": t.key, "label": t.label, "families": t.families, "style": t.style}
            for t in prompt_targets.TARGETS
        ],
        "vision_models": [{"value": path, "label": label} for label, path in models],
    }


@router.get("/caption-download", dependencies=[Depends(require_owner_mode)])
def caption_download():
    """The caption model that is downloading now: {name, percent}, or null."""
    from ruinedfooocus.features.image_processing.caption_downloads import active_download

    return {"download": active_download()}


@router.post("/caption-download/stop", dependencies=[Depends(require_owner_mode)])
def stop_caption_download():
    from ruinedfooocus.features.image_processing.caption_downloads import stop_download

    return {"stopped": stop_download()}


@router.post("/caption", dependencies=[Depends(require_owner_mode)])
def caption_image(payload: CaptionRequest):
    """A prompt for a picture: Danbooru tags for drawn characters, else words from the
    best installed vision model."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    from ruinedfooocus.core.preparation import plain_error
    from ruinedfooocus.features.image_processing import interrogate
    from ruinedfooocus.features.prompting import image_to_prompt, prompt_targets

    target = prompt_targets.BY_KEY.get(payload.target)
    if payload.target and target is None:
        raise HTTPException(400, f"Unknown target. Use one of {', '.join(prompt_targets.BY_KEY)}.")
    extra = " ".join(part for part in (target and target.guide, payload.extra_instructions) if part)
    img_path = Path(payload.image_path).expanduser().resolve()
    if not img_path.is_file():
        raise HTTPException(404, "Source image not found.")
    try:
        # Opened here, not by llama.cpp: that reads no WebP, AVIF or HEIC.
        with Image.open(img_path) as image:
            picture = ImageOps.exif_transpose(image).convert("RGBA")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(400, f"{img_path.name} is not a picture RF can read.") from error
    kind = "anime" if payload.style.strip().lower() == "anime" else payload.engine
    if kind not in interrogate.looks:
        raise HTTPException(400, f"Unknown engine {kind}. Use one of {list(interrogate.looks)}.")
    try:
        text = interrogate.queued_caption(
            picture,
            kind,
            style=payload.style,
            extra_instructions=extra,
            vision_model=payload.vision_model,
            detail=payload.detail,
            anime_tagger=payload.anime_tagger,
        )
    except CancelledError:  # The user stopped the model's download.
        return {"caption": "", "stopped": True}
    except (OSError, ValueError, RuntimeError) as error:
        error = plain_error(error)  # A lost connection or a full disk in plain words.
        raise HTTPException(400, str(error) or "The picture could not be described.") from error
    if not (text or "").strip():
        raise HTTPException(400, "The picture could not be described.")
    tags = image_to_prompt.normalize_style(payload.style) == "tags"
    return {"caption": prompt_targets.finish(text, target if tags else None) or text.strip()}
