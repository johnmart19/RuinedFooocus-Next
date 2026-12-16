"""Chat tools that make videos, 3D models, music and speech.

Each call starts an ordinary generation job, the same one the Video, 3D and Audio
workspaces and the API run, so it uses the model's own ComfyUI workflow (or
audio.cpp) with its own settings and downloads. The reply carries a
``[[rf-job:<id>]]`` marker the Chat page shows as the live job: progress, then the
video, audio or 3D model. Offered only with image actions set to Run, and only for
media with an installed model; each tool lists those models and what they need.
"""

import json
from pathlib import Path

MEDIA_TOOLS = {"generate_video": "video", "generate_3d": "3d", "generate_audio": "audio"}
WHAT = {"video": "a video", "3d": "a 3D model", "audio": "audio: music, sound or speech"}
PICTURES = ("attached", "latest")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

GUIDANCE = (
    "Media tools: generate_video, generate_3d and generate_audio start a job in the "
    "app and show it in the chat as it runs. Call one only when the current request "
    "asks for that medium. Pick a model from the tool's list by what it is for; for "
    "speech, one whose language matches the text (a Japanese model speaks only "
    "Japanese). By what it needs: a model "
    "that needs a picture takes the user's attached picture ('attached') or the latest "
    "generated image ('latest'); one that needs a prompt takes your concise "
    "description of the requested result. For speech, the prompt is the exact text to "
    "speak. Do not claim the result is ready: the app shows it when the job finishes."
)


def installed(media):
    """[{value, label, needs, accepts, from_prompt}] for the installed models of media."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation.comfy_templates import (
        media_settings,
        model_kind,
        template_for,
    )

    found = []
    for name in shared.models.get_names("checkpoints"):
        path = shared.models.get_file("checkpoints", name)
        try:
            if path is None or model_kind(path) != media:
                continue
            settings = media_settings(path) or {}
            about = _template_about(template_for(path))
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
            }
        )
    if media == "audio":
        try:
            from ruinedfooocus.backends.audiocpp import models as audiocpp_models
            from ruinedfooocus.features.generation.audiocpp_pipeline import PREFIX

            for entry in audiocpp_models.installed_models(audiocpp_models.CREATE_TASKS):
                found.append(
                    {
                        "value": PREFIX
                        + (entry["package_id"] if entry["task"] == "tts" else entry["id"]),
                        "label": f"{entry['name']} ({entry.get('task_label') or entry['task']}, audio.cpp)",
                        "needs": [],
                        "accepts": [],
                        "from_prompt": True,
                        # audio.cpp's own summary names the language (Irodori: Japanese).
                        "about": " ".join(
                            part
                            for part in (
                                # First: descriptions are cut at 180 characters.
                                "Languages: " + ", ".join(entry["languages"]) + "."
                                if entry.get("languages")
                                else "",
                                str(entry.get("description") or ""),
                            )
                            if part
                        ),
                    }
                )
        except Exception:  # audio.cpp is optional.
            pass
    return found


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


def _describe(model):
    needs = []
    if "image" in model["needs"]:
        needs.append("needs a picture")
    elif "image" in model["accepts"]:
        needs.append("can use a picture")
    if model["from_prompt"]:
        needs.append("takes a prompt")
    about = " ".join(str(model.get("about") or "").split())
    if len(about) > 180:
        about = about[:177].rstrip() + "..."
    return (
        f"{model['value']}: {model['label']}"
        + (f" ({', '.join(needs)})" if needs else "")
        + (f" - {about}" if about else "")
    )


def schemas():
    """One tool per medium that has an installed model."""
    tools = []
    for name, media in MEDIA_TOOLS.items():
        models = installed(media)
        if not models:
            continue
        pictures = any("image" in m["needs"] or "image" in m["accepts"] for m in models)
        properties = {
            "model": {
                "type": "string",
                "enum": [m["value"] for m in models],
                "description": "Installed models: " + "; ".join(_describe(m) for m in models),
            },
            "prompt": {
                "type": "string",
                "maxLength": 12000,
                "description": "What to make (for speech: the exact words). Empty for a model that only takes a picture.",
            },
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


def start(name, arguments, *, attached=(), owner=None):
    """Validate one media tool call and queue its job; returns the job id."""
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
        raise MediaToolError(f"Model {args.get('model')!r} is not an installed {media} model.")
    prompt = str(args.get("prompt") or "").strip()[:12000]
    picture = None
    if args.get("picture") in PICTURES or "image" in model["needs"]:
        picture = latest_image(attached if args.get("picture") != "latest" else ())
        if picture is None and "image" in model["needs"]:
            raise MediaToolError(
                "This model needs a picture: attach one or generate an image first."
            )
    if not prompt and not picture:
        raise MediaToolError("Describe what to make, or give the model a picture.")

    from ruinedfooocus.server.routes.generation import submit_job
    from ruinedfooocus.server.schemas import GenerationJobRequest

    request = GenerationJobRequest(
        checkpoint=model["value"],
        prompt=prompt,
        origin="chat",
        **(
            {"media_image": picture}
            if picture and "image" in (model["needs"] + model["accepts"])
            else {}
        ),
    )
    return submit_job(request, owner)["job_id"]


def marker(job_id):
    return f"[[rf-job:{job_id}]]"
