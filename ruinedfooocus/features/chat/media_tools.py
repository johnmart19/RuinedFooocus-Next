"""Chat tools that make videos, 3D models, music and speech.

Each call starts an ordinary generation job, the same one the Video, 3D and Audio
workspaces and the API run, so it uses the model's own ComfyUI workflow (or
audio.cpp) with its own settings and downloads. The reply carries a
``[[rf-job:<id>]]`` marker the Chat page shows as the live job: progress, then the
video, audio or 3D model. Offered only with image actions set to Run, and only for
media with an installed model; each tool lists those models and what they need.
"""

import json
import re
from pathlib import Path

MEDIA_TOOLS = {"generate_video": "video", "generate_3d": "3d", "generate_audio": "audio"}
WHAT = {"video": "a video", "3d": "a 3D model", "audio": "audio: music, sound or speech"}
PICTURES = ("attached", "latest")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

MEDIA_GUIDANCE = (
    "Media tools: use one only when the current message asks for that medium. "
    "Keep the requested details. The app shows the job and result."
)
GUIDANCE = (
    "Media tools: use one only when the current message asks for that medium (to "
    "say, narrate or read aloud, a song, podcast or sound is audio). Pick the model "
    "by what it is for; for speech one whose language matches the text, given as "
    "the exact words. Several speakers: a dialogue model in its format, one preset "
    "voice per speaker in order. The app shows the job and result."
)
# Kokoro voice ids name language and gender: af_heart is American English, female.
VOICE_CODE = (
    "Voice ids: first letter the accent (a American English, b British English, e "
    "Spanish, f French, h Hindi, i Italian, j Japanese, p Brazilian Portuguese, z "
    "Chinese), second letter f female or m male, then the name."
)


def _speed(model):
    """The job fields that make a video model fast with an installed few-step LoRA."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation import speed_loras

    return speed_loras.job_fields(model, shared.models.get_names("loras"))


def _clip_length(settings):
    """{"seconds", "fps", "frames": its default, min, max, step} of a video model whose
    workflow takes a frame count at a known rate, else None."""
    frames, rate = settings.get("length") or {}, settings.get("frame_rate") or {}
    count, fps = frames.get("default"), rate.get("default")
    if not (isinstance(count, int) and isinstance(fps, int | float) and count > 1 and fps > 0):
        return None
    return {"seconds": round(count / fps, 1), "fps": fps, "frames": frames}


def _frames(clip, seconds):
    """The frame count the model accepts nearest to ``seconds``, at most its default:
    video models fall apart, or run out of memory, past the length they are made for."""
    limits = clip["frames"]
    low, step = int(limits.get("min") or 1), int(limits.get("step") or 1)
    wanted = max(low, min(float(seconds) * clip["fps"], limits["default"]))
    return low + round((wanted - low) / step) * step


def _lyrics(options):
    """The option a music model takes the words to sing in, or None."""
    return next(
        (one["name"] for one in options or () if str(one.get("label")).lower() == "lyrics"), None
    )


def installed(media):
    """[{value, label, needs, accepts, from_prompt}] for the installed models of media."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation.comfy_templates import (
        media_settings,
        model_kind,
        options,
        template_for,
    )

    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.models import model_tasks
    from ruinedfooocus.features.models.utility_models import is_image_utility

    suggested = (
        model_tasks.suggested_templates(
            shared.path_manager,
            configured_cache_root(shared.path_manager) / "popular",
            media=media,
            card=model_tasks.card_bytes(),
        )
        if media == "3d"
        else ()
    )
    found = []
    for name in shared.models.get_names("checkpoints"):
        path = shared.models.get_file("checkpoints", name)
        try:
            if path is None or model_kind(path) != media:
                continue
            # A tool's own model (RT-DETR for pose detection) is not a generator.
            if is_image_utility(shared.models.get_models_by_path("checkpoints", name, fetch=False)):
                continue
            settings = media_settings(path) or {}
            if set(settings.get("needs") or ()) - {"image"}:
                continue  # A video upscaler: Chat has no video to give it.
            template = template_for(path)
            about = _brief(_template_about(template))
            words = _lyrics(options(template)) if media == "audio" else None
        except Exception:
            continue
        found.append(
            {
                "value": name,
                "label": Path(name).stem.replace("_", " "),
                "needs": list(settings.get("needs") or []),
                "accepts": list(settings.get("accepts") or []),
                "from_prompt": bool(settings.get("from_prompt")),
                "about": about,
                "detailed": bool(settings.get("detailed")),
                "suggested": settings.get("template") in suggested,
                "kind": media,
                "lyrics": (template, words) if words else None,
                "length": _clip_length(settings) if media == "video" else None,
            }
        )
    if media == "3d":  # The suggested model, then coloured ones: the first is the likeliest pick.
        found.sort(key=lambda model: (not model["suggested"], not model["detailed"]))
    if media == "audio":
        try:
            from ruinedfooocus.backends.audiocpp import models as audiocpp_models
            from ruinedfooocus.backends.audiocpp import server as audiocpp_server
            from ruinedfooocus.features.generation.audiocpp_pipeline import PREFIX, REQUEST_GROUP

            for entry in audiocpp_models.installed_models(audiocpp_models.CREATE_TASKS):
                if audiocpp_server.too_large(entry["package_id"]):
                    continue  # Larger than this GPU: it would be refused.
                speakers = _speakers(entry["id"])
                words = None
                if entry["task"] == "music":
                    settings = audiocpp_models.model_settings(entry["id"]) or {}
                    words = _lyrics(settings.get("options"))
                found.append(
                    {
                        # A model with a language option speaks the language it is
                        # told (FireRedTTS3 defaults to Chinese): its listed choices.
                        "language": _language(entry),
                        # Voice design reads the voice description from an option.
                        "voice_option": _voice_option(entry),
                        # OmniVoice takes only its own words for a voice.
                        "voice_words": audiocpp_models.OMNIVOICE_DESIGN_WORDS
                        if entry["family"] == "omnivoice"
                        else None,
                        "value": PREFIX
                        + (entry["package_id"] if entry["task"] == "tts" else entry["id"]),
                        "label": f"{entry['name']} ({entry.get('task_label') or entry['task']})",
                        "kind": entry["task"],
                        "needs": [],
                        "accepts": [],
                        "from_prompt": True,
                        # audio.cpp's own summary names the language (Irodori: Japanese).
                        "speakers": speakers,
                        "lyrics": (REQUEST_GROUP, words) if words else None,
                        "about": " ".join(
                            part
                            for part in (
                                # First: descriptions are cut at 180 characters.
                                "Languages: " + ", ".join(entry["languages"]) + "."
                                if entry.get("languages")
                                else "",
                                f"Dialogue for up to {speakers['max']} speakers, written like: "
                                f"{speakers['example']!r}."
                                if speakers
                                else "",
                                _brief(entry.get("description")),
                            )
                            if part
                        ),
                    }
                )
        except Exception:  # audio.cpp is optional.
            pass
    return found


# Language names for the codes audio.cpp models list, so "English" finds "en" and
# "en" finds "English" (models list either).
LANGUAGE_NAMES = {
    "ar": "Arabic", "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali",
    "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek", "en": "English",
    "es": "Spanish", "et": "Estonian", "fa": "Persian", "fi": "Finnish", "fr": "French",
    "he": "Hebrew", "hi": "Hindi", "hr": "Croatian", "hu": "Hungarian",
    "id": "Indonesian", "it": "Italian", "ja": "Japanese", "ka": "Georgian",
    "km": "Khmer", "ko": "Korean", "lo": "Lao", "lt": "Lithuanian", "lv": "Latvian",
    "mk": "Macedonian", "ms": "Malay", "my": "Burmese", "nl": "Dutch",
    "no": "Norwegian", "pa": "Punjabi", "pl": "Polish", "pt": "Portuguese",
    "ro": "Romanian", "ru": "Russian", "sk": "Slovak", "sl": "Slovenian",
    "sr": "Serbian", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil", "th": "Thai",
    "tl": "Tagalog", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu",
    "vi": "Vietnamese", "yue": "Cantonese", "zh": "Chinese",
}  # fmt: skip


def _match_language(language, choices):
    """The listed choice for ``language``, given as listed, as a code or as a name
    (English, en, en-US all find en; en finds English), else None."""
    wanted = language.strip().lower()
    lowered = {choice.lower(): choice for choice in choices}
    if wanted in lowered:
        return lowered[wanted]
    names = {code: name.lower() for code, name in LANGUAGE_NAMES.items()}
    base = wanted.split("-")[0].split("_")[0]
    code = base if base in names else next((c for c, n in names.items() if n == wanted), None)
    if code is None:
        return None
    for choice in choices:
        listed = choice.lower()
        if listed == code or listed.split("-")[0] == code or listed == names[code]:
            return choice
    return None


def _language(entry):
    """{default, choices} for an audio.cpp model that takes a language, else None."""
    try:
        from ruinedfooocus.backends.audiocpp import models as audiocpp_models

        settings = audiocpp_models.model_settings(entry["id"]) or {}
    except Exception:
        return None
    option = next((o for o in settings.get("options") or [] if o["name"] == "language"), None)
    if option is None:
        return None
    choices = [
        str(c.get("value") if isinstance(c, dict) else c) for c in option.get("choices") or []
    ] or [str(code) for code in entry.get("languages") or []]
    return {"default": option.get("default"), "choices": choices}


def _voice_option(entry):
    """The option a voice-design model reads the voice description from, or None."""
    if entry.get("task") != "design":
        return None
    try:
        from ruinedfooocus.backends.audiocpp import models as audiocpp_models

        settings = audiocpp_models.model_settings(entry["id"]) or {}
    except Exception:
        return None
    names = {o["name"] for o in settings.get("options") or []}
    return audiocpp_models.DESIGN_OPTION if audiocpp_models.DESIGN_OPTION in names else None


def _speakers(model_id):
    """A dialogue model's speaker setting: {option, kind, max, example}, or None."""
    try:
        from ruinedfooocus.backends.audiocpp import models as audiocpp_models

        settings = audiocpp_models.model_settings(model_id) or {}
    except Exception:
        return None
    for option in settings.get("options") or []:
        if option.get("kind") in ("SPEAKERS", "VOICE_PAIRS") and settings.get("dialogue_example"):
            return {
                "option": option["name"],
                "kind": option["kind"],
                "max": int(option.get("max_items") or 4),
                "example": settings["dialogue_example"],
                "presets": [choice["value"] for choice in option.get("presets") or []],
            }
    return None


def _template_about(template_id):
    """The ComfyUI workflow's own one-line description (what it makes, languages)."""
    if not template_id:
        return ""
    try:
        from ruinedfooocus.features.generation.comfy_templates import template_index

        entry = template_index().get(template_id) or {}
        return str(entry.get("description") or entry.get("title") or "")
    except Exception:
        return ""


def _brief(text, limit=60):
    """A blurb's first sentence, at most ``limit`` characters: what the model is for."""
    text = " ".join(str(text or "").split())
    first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    return first if len(first) <= limit else first[: limit - 3].rstrip() + "..."


# Characters of model descriptions in one tool: every installed model stays in the
# enum, but describing 75 audio models filled an 8K context on its own.
DESCRIBE_BUDGET = 2400


def _described(models, budget=DESCRIBE_BUDGET):
    """The models to describe: taken in turn from each kind (speech, voice design,
    music, sound...) so every kind is represented, until the budget is spent."""
    groups: dict[str, list] = {}
    for model in models:
        groups.setdefault(model.get("kind") or "other", []).append(model)
    chosen, used = [], 0
    while any(groups.values()):
        for kind in list(groups):
            if not groups[kind]:
                continue
            model = groups[kind].pop(0)
            text = _describe(model)
            if used + len(text) > budget and chosen:
                return chosen
            chosen.append(model)
            used += len(text) + 2
    return chosen


def _describe(model):
    needs = []
    if "image" in model["needs"]:
        needs.append("needs a picture")
    elif "image" in model["accepts"]:
        needs.append("can use a picture")
    about = " ".join(str(model.get("about") or "").split())
    return (
        f"{model['value']}: {model['label']}"
        + (f" ({', '.join(needs)})" if needs else "")
        + (f" - {about}" if about else "")
    )


def _models_description(models):
    described = _described(models)
    rest = len(models) - len(described)
    return "; ".join(_describe(m) for m in described) + (
        f". {rest} more are installed: choose one of them only when the user names it."
        if rest
        else ""
    )


def missing(media_allowed):
    """What to tell the model about media switched on without a model that makes them."""
    gone = [WHAT[m].split(":")[0] for m in WHAT if m in media_allowed and not installed(m)]
    if not gone:
        return ""
    return (
        f"No installed model can make {' or '.join(gone)}: asked for one, say so and point to "
        "the Models page."
    )


def schemas(media_allowed=None):
    """One tool per medium that has an installed model (only ``media_allowed``)."""
    tools = []
    for name, media in MEDIA_TOOLS.items():
        if media_allowed is not None and media not in media_allowed:
            continue
        models = installed(media)
        if not models:
            continue
        pictures = any("image" in m["needs"] or "image" in m["accepts"] for m in models)
        properties = {
            "model": {"type": "string", "enum": [m["value"] for m in models]},
            "prompt": {
                "type": "string",
                "maxLength": 12000,
                "description": "The exact words to say, or what to make."
                if media == "audio"
                else "What to make.",
            },
        }
        if len(models) > 1:
            properties["model"]["description"] = _models_description(models)
        elif "image" in models[0]["needs"]:
            # One installed model needs no description (nothing to choose), only this.
            properties["model"]["description"] = "It needs a picture."
        presets = sorted({p for m in models for p in (m.get("speakers") or {}).get("presets", [])})
        if presets:
            properties["speakers"] = {
                "type": ["array", "null"],
                "items": {"type": "string", "enum": presets},
                "maxItems": max(m["speakers"]["max"] for m in models if m.get("speakers")),
                "description": "Dialogue models only: one preset voice per speaker, in the "
                "order the text tags them; null for one speaker. " + VOICE_CODE,
            }
        if any(m.get("voice_option") for m in models):
            properties["voice"] = {
                "type": ["string", "null"],
                "description": "Voice design models only: describe the voice to make "
                "(gender, age, tone, pace); null for other models.",
            }
        if any(m.get("language") for m in models):
            properties["language"] = {
                "type": ["string", "null"],
                "description": "Language of the text (en, ru...); null for the default.",
            }
        if any(m.get("lyrics") for m in models):
            properties["lyrics"] = {
                "type": ["string", "null"],
                "maxLength": 12000,
                "description": "Songs only: the words to sing, with [Verse] and [Chorus] on "
                "lines of their own (the prompt then says how it sounds); null for speech, "
                "sounds and music without singing.",
            }
        clips = [m["length"]["seconds"] for m in models if m.get("length")]
        if clips:
            properties["seconds"] = {
                "type": ["number", "null"],
                "minimum": 1,
                "maximum": max(clips),
                "description": f"Clip length: 2 for a short one, null for the usual "
                f"{max(clips):g}. Time to make it grows with it.",
            }
        if media == "3d":
            from ruinedfooocus.features.generation.comfy_templates import (
                MESH_QUALITIES,
                MESH_QUALITY_OPTION,
            )

            properties["quality"] = {
                "type": ["string", "null"],
                "enum": [*MESH_QUALITIES, None],
                "description": (
                    f"3D mesh detail level (null uses {MESH_QUALITY_OPTION['default']}). "
                    "High and Best keep fine details such as faces, fingers and lace."
                ),
            }
        if pictures:
            properties["picture"] = {
                "type": ["string", "null"],
                "enum": [*PICTURES, None],
                "description": "attached, latest (generated) or null.",
            }
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"Make {WHAT[media]}.",
                    "strict": True,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                        "additionalProperties": False,
                    },
                },
            }
        )
    return tools


def latest_image(attached=()):
    """The newest picture: one attached to this message, else the latest Chat image,
    else the newest image in the outputs folder."""
    for path in attached:
        if Path(path).suffix.lower() in IMAGE_SUFFIXES and Path(path).is_file():
            return str(path)
    try:
        from ruinedfooocus.features.chat.llama_vision import _generated_images

        for path in reversed(list(_generated_images.values())):
            if Path(path).is_file():
                return str(path)
    except Exception:
        pass
    try:
        import ruinedfooocus.app.state as shared

        root = Path(shared.path_manager.model_paths["temp_outputs_path"])
        newest = max(
            (p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda p: p.stat().st_mtime,
            default=None,
        )
        return str(newest) if newest else None
    except Exception:
        return None


class MediaToolError(ValueError):
    """A media tool call that cannot start; the message is shown in the chat."""


class NeedsPicture(MediaToolError):
    """The model works from a picture and there is none; ``prompt`` draws a fitting one."""

    prompt = ""


def _speaks(model, models, args):
    """Another installed speech model of the same kind when the one picked does not
    speak the asked language (gpt-oss picked Kokoro for Ukrainian, which Supertonic
    speaks): fixed here instead of adding rules to every turn's prompt."""
    language = str(args.get("language") or "").strip()
    choices = (model.get("language") or {}).get("choices")
    if not language or not choices or _match_language(language, choices) is not None:
        return model
    if args.get("speakers") or model.get("voice_option"):
        return model  # Voices and designs belong to the model picked.
    for other in models:
        others = (other.get("language") or {}).get("choices")
        if (
            other is not model
            and other.get("kind") == model.get("kind")
            and not other.get("voice_option")
            and others
            and _match_language(language, others) is not None
        ):
            return other
    return model


def _closest(name, models):
    """The installed model a slightly wrong name means: small models write
    "hunyuan3d-dit-v2-fp16" for "hunyuan3d-dit-v2_fp16". None when it is another model."""
    import difflib

    def plain(value):
        value = re.sub(r"\.(?:safetensors|gguf|ckpt|pth?|sft)$", "", str(value or "").lower())
        return re.sub(r"[^a-z0-9]+", "", value)

    wanted = plain(name)
    if len(wanted) < 4:
        return None
    names = {plain(value): model for value, model in models.items()}
    if wanted in names:
        return names[wanted]
    near = difflib.get_close_matches(wanted, names, n=2, cutoff=0.9)
    # Two that are equally near (v2 and v3) would be a guess.
    return names[near[0]] if len(near) == 1 else None


def start(name, arguments, *, attached=(), owner=None, latest=True):
    """Validate one media tool call and queue its job; returns the job id. With
    latest=False (MCP and other outside callers) a picture is only one they sent,
    never the newest Chat or output image."""
    media = MEDIA_TOOLS.get(name)
    if media is None:
        raise MediaToolError(f"Unknown media tool: {name}")
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
    except (TypeError, ValueError) as error:
        raise MediaToolError("The tool arguments are not valid JSON.") from error
    if not isinstance(args, dict):
        raise MediaToolError("The tool arguments must be a JSON object.")
    models = {m["value"]: m for m in installed(media)}
    model = models.get(args.get("model")) or _closest(args.get("model"), models)
    if model is None:
        place = {"video": "Video", "3d": "3D", "audio": "Audio"}.get(media, media)
        if not models:
            raise MediaToolError(
                f"No {media} model is installed. Install one in RuinedFooocus under "
                f"Models → {place}."
            )
        if not args.get("model"):
            raise MediaToolError(
                f"Name the {media} model to use: one of {', '.join(sorted(models))}."
            )
        raise MediaToolError(
            f"{args.get('model')!r} is not an installed {media} model; installed: "
            f"{', '.join(sorted(models))}."
        )
    model = _speaks(model, models.values(), args)
    prompt = str(args.get("prompt") or "").strip()[:12000]
    picture = None
    if args.get("picture") in PICTURES or "image" in model["needs"]:
        if latest:
            picture = latest_image(attached if args.get("picture") != "latest" else ())
        else:
            picture = next(
                (
                    str(p)
                    for p in attached
                    if Path(p).suffix.lower() in IMAGE_SUFFIXES and Path(p).is_file()
                ),
                None,
            )
        if picture is None and "image" in model["needs"]:
            error = NeedsPicture(
                "This model needs a picture: attach one or make one in this chat first "
                "(over the API: image_base64)."
            )
            if prompt:
                error.prompt = (
                    f"{prompt}, the whole subject in view, centered, isolated on a plain "
                    "white background, no ground, no shadow"
                    if media == "3d"
                    else prompt
                )
            raise error
    if not prompt and not picture:
        raise MediaToolError("Describe what to make, or give the model a picture.")

    from ruinedfooocus.server.routes.generation import submit_job
    from ruinedfooocus.server.schemas import GenerationJobRequest

    options = {}
    voices = args.get("speakers") or []
    # Small models name one voice as plain text.
    voices = [voices] if isinstance(voices, str) else [str(v) for v in voices]
    if voices:
        speakers = model.get("speakers")
        if not speakers:
            raise MediaToolError(f"{model['label']} speaks with one voice; it takes no speakers.")
        if len(voices) > speakers["max"]:
            raise MediaToolError(f"{model['label']} takes at most {speakers['max']} speakers.")
        unknown = [v for v in voices if v not in speakers["presets"]]
        if unknown:
            raise MediaToolError(f"Unknown preset voice: {unknown[0]}")
        from ruinedfooocus.features.generation.audiocpp_pipeline import REQUEST_GROUP

        value = (
            ",".join(voices)
            if speakers["kind"] == "SPEAKERS"
            else json.dumps([{"audio": v, "text": ""} for v in voices])
        )
        options = {REQUEST_GROUP: {speakers["option"]: value}}
    voice = str(args.get("voice") or "").strip()
    if model.get("voice_option"):
        if not voice:
            raise MediaToolError(f"{model['label']} makes a new voice: describe it in voice.")
        words = model.get("voice_words")
        if words:
            lowered = voice.lower()
            kept = [word for word in words if word in lowered]
            # "female" also contains "male": keep the longer word only.
            kept = [w for w in kept if not any(w != o and w in o for o in kept)]
            if not kept:
                raise MediaToolError(
                    f"{model['label']} describes a voice with these words only: " + ", ".join(words)
                )
            voice = ", ".join(kept)
        from ruinedfooocus.features.generation.audiocpp_pipeline import REQUEST_GROUP

        options.setdefault(REQUEST_GROUP, {})[model["voice_option"]] = voice[:2000]
    language = str(args.get("language") or "").strip()
    if language and model.get("language"):
        choices = model["language"]["choices"]
        match = _match_language(language, choices)
        if choices and match is None:
            raise MediaToolError(
                f"{model['label']} does not list {language!r}; it takes: " + ", ".join(choices[:24])
            )
        from ruinedfooocus.features.generation.audiocpp_pipeline import REQUEST_GROUP

        options.setdefault(REQUEST_GROUP, {})["language"] = match or language
    words = str(args.get("lyrics") or "").strip()[:12000]
    if words:
        if not model.get("lyrics"):
            singers = [one["label"] for one in models.values() if one.get("lyrics")]
            raise MediaToolError(
                f"{model['label']} does not sing; models that do: {', '.join(singers)}."
            )
        # Chat models write "[Verse] words"; the music models want the tag on its own line.
        words = re.sub(r"[ \t]*(\[[^\]\n]+\])[ \t]*", r"\n\1\n", words)
        words = re.sub(r"\n{2,}(?!\[)", "\n", words).strip()
        group, option = model["lyrics"]
        options.setdefault(group, {})[option] = words
    if media == "3d":
        from ruinedfooocus.features.generation.comfy_templates import (
            MESH_QUALITIES,
            MESH_QUALITY,
            MESH_QUALITY_OPTION,
            template_for,
        )

        quality = str(args.get("quality") or MESH_QUALITY_OPTION["default"]).strip()
        if quality not in MESH_QUALITIES:
            raise MediaToolError(
                f"Unknown 3D quality {quality!r}; choose one of {', '.join(MESH_QUALITIES)}."
            )
        template_id = template_for(model["value"])
        if template_id:
            options.setdefault(template_id, {})[MESH_QUALITY] = quality
    request = GenerationJobRequest(
        checkpoint=model["value"],
        prompt=prompt,
        origin="chat",
        comfy_template_options=options,
        **(_speed(model["value"]) if media == "video" else {}),
        **(
            {"video_length": _frames(model["length"], args["seconds"])}
            if model.get("length") and isinstance(args.get("seconds"), int | float)
            else {}
        ),
        **(
            {"media_image": picture}
            if picture and "image" in (model["needs"] + model["accepts"])
            else {}
        ),
    )
    job_id = submit_job(request, owner)["job_id"]
    _started[int(job_id)] = (name, json.dumps(args, ensure_ascii=False))
    while len(_started) > 200:
        _started.pop(next(iter(_started)))
    return job_id


def marker(job_id):
    return f"[[rf-job:{job_id}]]"


_MARKER = re.compile(r"\s*\[\[rf-job:-?\d+\]\]")
_started = {}  # job id: (tool, arguments), to replay the call in the conversation


def replay(content, call_id):
    """An earlier reply that started a job, as the tool call it was. Shown as text, a
    model copies the marker instead of calling the tool, with a number of its own: the
    chat then showed another job's result."""
    if not isinstance(content, str) or not (found := _MARKER.search(content)):
        return []
    said = without_markers(content)
    job = _started.get(int(re.search(r"-?\d+", found.group()).group()))
    if job is None:  # Made before RF was restarted.
        return [{"role": "assistant", "content": said or "The result is shown above."}]
    call = {"id": call_id, "type": "function", "function": {"name": job[0], "arguments": job[1]}}
    return [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": "Job started. Its result is displayed to the user when it is ready.",
        },
        {"role": "assistant", "content": said or "It is being made."},
    ]


def without_markers(text):
    return _MARKER.sub("", text).strip()


def answered(text):
    """A model's own reply: a marker it typed started nothing, so it says that instead."""
    if not _MARKER.search(text):
        return text
    return (without_markers(text) + "\n\nNo new job was started. Ask again to make it.").strip()
