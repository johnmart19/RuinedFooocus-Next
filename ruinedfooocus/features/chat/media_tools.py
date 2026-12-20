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

GUIDANCE = (
    "Media tools: generate_video, generate_3d and generate_audio start a job in the "
    "app and show it in the chat as it runs. Call one only when the current request "
    "asks for that medium. A request to say, speak, voice, narrate or read something "
    "aloud, or for a spoken dialogue, conversation, podcast, song or sound, asks for "
    "audio: call generate_audio rather than writing the script as text. Pick a model from the tool's list by what it is for; for "
    "speech, one whose language matches the text (a Japanese model speaks only "
    "Japanese). By what it needs: a model "
    "that needs a picture takes the user's attached picture ('attached') or the latest "
    "generated image ('latest'); one that needs a prompt takes your concise "
    "description of the requested result. For speech, the prompt is the exact text to "
    "speak. For a conversation between several people, pick a model whose entry gives a "
    "dialogue format, write the text in exactly that format, and give one preset voice "
    "per speaker in 'speakers', in the order the text tags them (without voices the "
    "speakers sound alike or lines repeat). Do not claim the result is ready: the app "
    "shows it when the job finishes."
)
# Kokoro voice ids name language and gender: af_heart is American English, female.
VOICE_CODE = (
    "Voice ids: first letter the accent (a American English, b British English, e "
    "Spanish, f French, h Hindi, i Italian, j Japanese, p Brazilian Portuguese, z "
    "Chinese), second letter f female or m male, then the name."
)


def installed(media):
    """[{value, label, needs, accepts, from_prompt}] for the installed models of media."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation.comfy_templates import (
        media_settings,
        model_kind,
        template_for,
    )

    from ruinedfooocus.features.models.utility_models import is_image_utility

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
            about = _brief(_template_about(template_for(path)))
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
                "kind": media,
            }
        )
    if media == "audio":
        try:
            from ruinedfooocus.backends.audiocpp import models as audiocpp_models
            from ruinedfooocus.backends.audiocpp import server as audiocpp_server
            from ruinedfooocus.features.generation.audiocpp_pipeline import PREFIX

            for entry in audiocpp_models.installed_models(audiocpp_models.CREATE_TASKS):
                if audiocpp_server.too_large(entry["package_id"]):
                    continue  # Larger than this GPU: it would be refused.
                speakers = _speakers(entry["id"])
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
                        "label": f"{entry['name']} ({entry.get('task_label') or entry['task']}, audio.cpp)",
                        "kind": entry["task"],
                        "needs": [],
                        "accepts": [],
                        "from_prompt": True,
                        # audio.cpp's own summary names the language (Irodori: Japanese).
                        "speakers": speakers,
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


def _brief(text, limit=100):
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
    if model["from_prompt"]:
        needs.append("takes a prompt")
    about = " ".join(str(model.get("about") or "").split())
    if len(about) > 160:
        about = about[:157].rstrip() + "..."
    return (
        f"{model['value']}: {model['label']}"
        + (f" ({', '.join(needs)})" if needs else "")
        + (f" - {about}" if about else "")
    )


def _models_description(models):
    described = _described(models)
    rest = len(models) - len(described)
    return (
        "Installed models: "
        + "; ".join(_describe(m) for m in described)
        + (
            f". {rest} more are installed: choose one of them only when the user names it."
            if rest
            else ""
        )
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
            "model": {
                "type": "string",
                "enum": [m["value"] for m in models],
                "description": _models_description(models),
            },
            "prompt": {
                "type": "string",
                "maxLength": 12000,
                "description": "What to make (for speech: the exact words). Empty for a model that only takes a picture.",
            },
        }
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
                "description": "Speech models that list Languages: the language of the text, "
                "as a name or a code (English or en); null for the model's default.",
            }
        if pictures:
            properties["picture"] = {
                "type": ["string", "null"],
                "enum": [*PICTURES, None],
                "description": "attached: the picture attached to the user's message; latest: the latest generated image; null: none.",
            }
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"Start making {WHAT[media]} with an installed model; the app shows the job and its result.",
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
    models = {m["value"]: m for m in installed(media)}
    model = models.get(args.get("model"))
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
            raise MediaToolError(
                "This model needs a picture: attach one or generate an image first."
                if latest
                else "This model needs a picture: send one as image_base64."
            )
    if not prompt and not picture:
        raise MediaToolError("Describe what to make, or give the model a picture.")

    from ruinedfooocus.server.routes.generation import submit_job
    from ruinedfooocus.server.schemas import GenerationJobRequest

    options = {}
    voices = [str(v) for v in args.get("speakers") or []]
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
    request = GenerationJobRequest(
        checkpoint=model["value"],
        prompt=prompt,
        origin="chat",
        comfy_template_options=options,
        **(
            {"media_image": picture}
            if picture and "image" in (model["needs"] + model["accepts"])
            else {}
        ),
    )
    return submit_job(request, owner)["job_id"]


def marker(job_id):
    return f"[[rf-job:{job_id}]]"
