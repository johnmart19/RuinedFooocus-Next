"""Image captioning through native Transformers and the shared serial worker."""

from functools import lru_cache
from pathlib import Path
import json
import logging
import os

import torch

from ruinedfooocus.features.image_processing.caption_runtime import caption_device, run_caption


@lru_cache(maxsize=1)
def caption_model(kind):
    from transformers import (
        AutoProcessor,
        BlipForConditionalGeneration,
        Florence2ForConditionalGeneration,
    )
    from ruinedfooocus.app.arguments import args

    options = {"local_files_only": args.offline or os.environ.get("RF_OFFLINE") == "1"}
    if kind == "brainblip":
        processor = AutoProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base", **options
        )
        model = BlipForConditionalGeneration.from_pretrained(
            "braintacles/brainblip", dtype=torch.float32, **options
        )
    elif kind == "florence-large":
        checkpoint = "florence-community/Florence-2-large"
        processor = AutoProcessor.from_pretrained(checkpoint, **options)
        model = Florence2ForConditionalGeneration.from_pretrained(
            checkpoint, dtype=torch.float32, **options
        )
    else:
        checkpoint = "florence-community/Florence-2-base"
        processor = AutoProcessor.from_pretrained(checkpoint, **options)
        model = Florence2ForConditionalGeneration.from_pretrained(
            checkpoint, dtype=torch.float32, **options
        )
    return processor, model


def brainblip_look(image, prompt, notify=None):
    processor, model = caption_model("brainblip")

    def infer(device):
        inputs = processor(image.convert("RGB"), return_tensors="pt").to(device)
        out = model.generate(
            **inputs, min_length=40, max_new_tokens=150, num_beams=5, repetition_penalty=1.40
        )
        return processor.decode(out[0], skip_special_tokens=True)

    return run_caption(model, infer)


def clip_look(image, prompt, notify=None):
    from clip_interrogator import Config, Interrogator
    from ruinedfooocus.app.state import path_manager
    from comfy import model_management

    def infer(device):
        config = Config(
            device=device,
            clip_model_name="ViT-L-14/openai",
            cache_path=str(Path(path_manager.model_paths["cache_path"]) / "clip-interrogator"),
        )
        config.apply_low_vram_defaults()
        interrogator = None
        try:
            if device.type != "cpu":
                model_management.free_memory(4 * 1024**3, device)
            with torch.inference_mode():
                interrogator = Interrogator(config)
                return interrogator.interrogate(image.convert("RGB"))
        finally:
            if interrogator is not None:
                for model in (interrogator.caption_model, interrogator.clip_model):
                    if model is not None:
                        model.to("cpu")

    device = caption_device()
    try:
        return infer(device)
    except torch.OutOfMemoryError:
        if device.type == "cpu":
            raise
        logging.warning("CLIP interrogation exceeded GPU memory; retrying on CPU.")
    return infer(torch.device("cpu"))


def _florence_infer(image, *, kind="florence", style=None):
    from ruinedfooocus.features.prompting.image_to_prompt import clean_prompt_output

    image = image.convert("RGB")
    task = "<CAPTION>" if style == "concise" else "<MORE_DETAILED_CAPTION>"
    processor, model = caption_model(kind)

    def infer(device):
        inputs = processor(text=task, images=image, return_tensors="pt").to(device)
        generated = model.generate(**inputs, max_new_tokens=2048, num_beams=6, do_sample=False)
        text = processor.batch_decode(generated, skip_special_tokens=False)[0]
        result = processor.post_process_generation(text, task=task, image_size=image.size)
        raw = result[task]
        return clean_prompt_output(raw, style=style) if style is not None else raw

    return run_caption(model, infer)


def florence_look(image, prompt, notify=None, *, style=None, **_kwargs):
    return _florence_infer(image, kind="florence", style=style)


def florence_large_look(image, prompt, notify=None, *, style=None, **_kwargs):
    return _florence_infer(image, kind="florence-large", style=style)


def vlm_look(
    image,
    prompt,
    notify=None,
    *,
    style="tags",
    extra_instructions="",
    vision_model=None,
    detail="standard",
    check_cancelled=None,
    prepared=None,
):
    """Describe an image into a styled prompt using a local Vision LLM (GGUF + mmproj)."""
    from concurrent.futures import CancelledError
    from ruinedfooocus.app import state as shared
    from ruinedfooocus.app.resource_lifecycle import service_pipeline
    from ruinedfooocus.features.chat.llama_models import local_models
    from ruinedfooocus.features.chat.llama_pipeline import pipeline as create_llama_pipeline
    from ruinedfooocus.features.chat.llama_vision import image_content
    from ruinedfooocus.features.chat.model_preparation import capture_model, prepare_chat_request
    from ruinedfooocus.features.prompting.image_to_prompt import (
        clean_prompt_output,
        resolve_vision_model,
        vlm_messages,
    )

    if prepared is None:
        chosen = resolve_vision_model(
            vision_model,
            settings_values=shared.settings.default_settings,
            local=local_models(),
            manager=shared.path_manager,
        )
        if not chosen:
            raise ValueError(
                "No local Vision LLM is installed. Install a vision GGUF + mmproj in Models, "
                "or switch Engine to Auto / Florence-2."
            )
        prepared = capture_model(
            chosen,
            shared.settings.default_settings,
            shared.path_manager,
            vision=True,
            local=local_models(),
        )
        if not prepared.present:
            prepare_chat_request({"_chat_preparation": prepared}, cancelled=None)

    llama = create_llama_pipeline()
    try:
        if check_cancelled:
            check_cancelled()
        resident = service_pipeline("chat")
        if resident is not None and resident is not llama:
            resident.unload()
        llama.load_base_model(
            str(prepared.model),
            vision=True,
            prepared=prepared,
            check_cancelled=check_cancelled,
        )
        if check_cancelled:
            check_cancelled()
        payload = image_content(image, detail=detail)
        messages = vlm_messages(payload, style=style, extra_instructions=extra_instructions)
        parts = []

        def collect(chunk):
            if check_cancelled:
                check_cancelled()
            for item in chunk.get("choices", []):
                text = item.get("delta", {}).get("content")
                if text:
                    parts.append(text)

        parameters = {
            "stream": True,
            "_rf_task": "image_to_prompt",
            "reasoning_effort": "none",
            "max_tokens": max(256, int(prepared.settings.get("llm_hp_max_tokens", 384) or 384)),
            "temperature": 0.3,
            "messages": messages,
        }
        llama.llm.handle_chat_completions(parameters, collect)
        if check_cancelled:
            check_cancelled()
        return clean_prompt_output("".join(parts), style=style)
    except CancelledError:
        raise
    finally:
        llama.unload()


def anime_look(image, prompt, notify=None, **_kwargs):
    """Danbooru tags with recognized characters and series (PixAI tagger)."""
    from ruinedfooocus.features.image_processing.anime_tagger import format_tags, tag_image

    return format_tags(tag_image(image))


def _anime_tags(image):
    """Tagger result for Auto, or None when the tagger cannot run (offline, no model)."""
    from ruinedfooocus.features.image_processing.anime_tagger import tag_image

    try:
        return tag_image(image)
    except Exception as error:  # Auto must still describe the image.
        logging.warning("Anime tagger unavailable, describing without it: %s", error)
        return None


def _identity_instruction(extra_instructions, tags):
    """Add the tagger's character name and confident details for a Vision LLM."""
    from ruinedfooocus.features.image_processing.anime_tagger import vision_hint

    hint = vision_hint(tags)
    if not hint:
        return extra_instructions
    return f"{extra_instructions or ''}\n{hint}".strip()


def _identity(image, anime_tagger):
    """Tagger result for the explicit prose engines, or None when switched off."""
    return _anime_tags(image) if anime_tagger else None


def auto_look(
    image,
    prompt,
    notify=None,
    *,
    style="tags",
    extra_instructions="",
    vision_model=None,
    detail="standard",
    anime_tagger=True,
    **kwargs,
):
    """Tags come from the character-aware anime tagger. Prose comes from the best local
    Vision LLM, otherwise Florence-2, and names any character the tagger recognized."""
    from ruinedfooocus.app import state as shared
    from ruinedfooocus.features.chat.llama_models import local_models
    from ruinedfooocus.features.image_processing.anime_tagger import (
        format_tags,
        identity_hint,
        looks_anime,
    )
    from ruinedfooocus.features.prompting.image_to_prompt import (
        installed_anime_vision,
        installed_vision_models,
        normalize_style,
        resolve_vision_model,
    )

    tags = _anime_tags(image) if anime_tagger else None
    if tags is not None and normalize_style(style) == "tags":
        return format_tags(tags)
    identity = identity_hint(tags) if tags is not None else ""
    chosen = resolve_vision_model(
        vision_model,
        settings_values=shared.settings.default_settings,
        local=local_models(),
        manager=shared.path_manager,
        auto_only=True,
    )
    if chosen and (not vision_model or vision_model == "Auto") and looks_anime(tags):
        # Prefer the anime-trained captioner for anime images when it is installed.
        chosen = installed_anime_vision(installed_vision_models(local=local_models())) or chosen
    if chosen:
        extra_instructions = _identity_instruction(extra_instructions, tags)
        return vlm_look(
            image,
            prompt,
            notify,
            style=style,
            extra_instructions=extra_instructions,
            vision_model=chosen,
            detail=detail,
            **kwargs,
        )
    description = florence_look(image, prompt, notify, style=style)
    return f"{identity}, {description}" if identity and description else description


looks = {
    "auto": auto_look,
    "anime": anime_look,
    "vlm": vlm_look,
    "florence": florence_look,
    "florence-large": florence_large_look,
    "brainblip": brainblip_look,
    "clip": clip_look,
}


def queued_caption(
    image,
    kind,
    notify=None,
    *,
    style=None,
    extra_instructions="",
    vision_model=None,
    detail="standard",
    anime_tagger=True,
):
    from ruinedfooocus.app.api_runtime import submit, wait_for_result

    label = {
        "auto": "Auto (Anime tagger / Vision LLM / Florence)",
        "anime": "Anime tagger (PixAI)",
        "vlm": "Vision LLM",
        "florence": "Florence-2",
        "florence-large": "Florence-2 Large",
        "brainblip": "BrainBLIP",
        "clip": "CLIP",
    }.get(kind, kind.title())
    message = f"{label} is creating your prompt. Waiting for the image worker."
    if callable(notify):
        notify(message)
    else:
        print(message, flush=True)
    uses_vlm = kind == "vlm"
    if kind == "auto":
        try:
            from ruinedfooocus.app import state as shared
            from ruinedfooocus.features.chat.llama_models import local_models
            from ruinedfooocus.features.prompting.image_to_prompt import resolve_vision_model

            uses_vlm = bool(
                resolve_vision_model(
                    vision_model,
                    settings_values=shared.settings.default_settings,
                    local=local_models(),
                    manager=shared.path_manager,
                    auto_only=True,
                )
            )
        except Exception:
            uses_vlm = False

    def operation(job, task_id):
        from ruinedfooocus.features.image_processing import transparency

        # Engines get the subject on white, never the pixels stored under transparency.
        transparent = transparency.has_transparent_background(image)
        picture = transparency.flatten(image) if transparent else image
        result = describe(job, picture, transparent)
        if not transparent:
            return result
        from ruinedfooocus.features.prompting.image_to_prompt import normalize_style

        as_tags = kind == "anime" or (style is not None and normalize_style(style) == "tags")
        return transparency.name_transparent_background(result, tags=as_tags)

    def describe(job, image, transparent):
        from ruinedfooocus.features.image_processing.transparency import VISION_NOTE

        fn = looks[kind]
        if kind in ("vlm", "auto", "florence", "florence-large"):
            kwargs = {"style": style}
            # Auto decides itself how to use the tagger; the explicit prose engines
            # only learn who is shown, when character recognition is on.
            tags = None if kind == "auto" else _identity(image, anime_tagger)
            if kind in ("vlm", "auto"):
                guidance = "\n".join(filter(None, (extra_instructions, VISION_NOTE)))
                kwargs.update(
                    extra_instructions=_identity_instruction(
                        guidance if transparent else extra_instructions, tags
                    ),
                    vision_model=vision_model,
                    detail=detail,
                    check_cancelled=job.check if hasattr(job, "check") else None,
                )
            if kind == "auto":
                kwargs["anime_tagger"] = anime_tagger
            result = fn(image, kind, notify, **kwargs)
            from ruinedfooocus.features.image_processing.anime_tagger import identity_hint

            identity = identity_hint(tags) if tags is not None else ""
            if identity and kind.startswith("florence") and result:
                return f"{identity}, {result}"
            return result
        result = fn(image, kind, notify)
        # Tagger output is already prompt-ready; generic cleaning would strip
        # emoticon tags such as ":p" and escaped character names.
        if style is not None and kind != "anime":
            from ruinedfooocus.features.prompting.image_to_prompt import clean_prompt_output

            return clean_prompt_output(result, style=style)
        return result

    operation.resource_group = "chat" if uses_vlm else "caption"
    # Upload callbacks otherwise race generation and its GPU memory controller.
    job = submit(operation)
    return wait_for_result(job)


def metadata_prompt(image):
    """Read only saved prompt text; a PNG recipe is not a textbox value."""
    try:
        parameters = image.info.get("parameters")
    except AttributeError:
        return None
    if not isinstance(parameters, str) or not parameters:
        return None
    try:
        metadata = json.loads(parameters)
    except ValueError:
        # Other tools also save ordinary, unstructured prompt text here.
        return parameters
    if isinstance(metadata, dict):
        metadata = {key.lower(): value for key, value in metadata.items()}
        for key in ("prompt", "raw_prompt"):
            if isinstance(metadata.get(key), str):
                return metadata[key]
    return None


def look(image, prompt, notify=None):
    selected = prompt.strip(" :")
    if selected in looks:
        return queued_caption(image, selected, notify)
    if prompt:
        return prompt
    saved_prompt = metadata_prompt(image)
    if saved_prompt is not None:
        return saved_prompt
    from ruinedfooocus.app.state import settings

    return queued_caption(image, settings.default_settings.get("interrogator", "florence"), notify)
