"""Strict model-output boundary; no resource preparation or compute imports.

The app supplies authority, captured settings and Preview/Run intent. Model
output supplies one instruction and, where applicable, the selected opaque ID.
"""

from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import dataclass, replace
import json
import re
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from uuid import uuid4

MAX_ARGUMENT_BYTES = 32768
MAX_PROMPT_CHARS = 12000
EDIT_OPERATIONS = ("edit", "inpaint", "outpaint")
PROCESS_OPERATIONS = ("upscale", "remove_background", "restore")
_OPAQUE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")
_SOURCE_FIELDS = frozenset(
    (
        "input_image",
        "reference_images",
        "mask_image",
        "mask",
        "image_reference",
        "source_id",
        "mask_id",
        "session_id",
        "editor_session",
        "editor_revision",
        "controlnet",
        "cn_selection",
        "cn_type",
    )
)


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return deepcopy(value)


def _thaw(value):
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return deepcopy(value)


class ImageToolValidationError(ValueError):
    def __init__(self, message, code="invalid_tool_call"):
        super().__init__(message)
        self.code = code


def _utf8_length(value):
    try:
        return len(value.encode("utf-8"))
    except UnicodeError as error:
        raise ImageToolValidationError("Image tool text must be valid UTF-8.") from error


@dataclass(frozen=True)
class ChatToolPermissions:
    """Immutable choices plus a server-side, per-browser revocation fence."""

    owner: tuple
    turn_id: str
    enable_image_generation: bool
    rewrite_image_prompt: bool
    update_create_prompt: bool
    prompt_target: str
    original_prompt: str | None
    session: object

    def __deepcopy__(self, memo):
        return self

    def check(self):
        self.session.check(self)


class ChatPermissionSession:
    """A newer turn/revocation invalidates only that authenticated browser owner."""

    def __init__(self):
        self._lock = RLock()
        self._turns = {}

    def __deepcopy__(self, memo):
        # Server-owned identities survive queue snapshots; owners remain isolated.
        return self

    def capture(
        self,
        owner,
        *,
        enable_image_generation=False,
        rewrite_image_prompt=False,
        update_create_prompt=False,
        prompt_target="new",
        original_prompt=None,
    ):
        if not isinstance(owner, tuple) or not owner:
            raise ValueError("Chat permissions require an authenticated app owner.")
        choices = (enable_image_generation, rewrite_image_prompt, update_create_prompt)
        if any(type(value) is not bool for value in choices):
            raise ValueError("Chat permissions must be explicit booleans.")
        if prompt_target not in ("new", "supplied"):
            raise ValueError("Choose a new or explicitly supplied image prompt.")
        if prompt_target == "supplied":
            if (
                not isinstance(original_prompt, str)
                or not original_prompt.strip()
                or len(original_prompt) > MAX_PROMPT_CHARS
                or "\x00" in original_prompt
            ):
                raise ValueError("Supply a bounded nonempty image prompt to preserve.")
            _utf8_length(original_prompt)
        elif original_prompt is not None:
            raise ValueError("A new image request cannot inherit an old image prompt.")
        result = ChatToolPermissions(
            owner, uuid4().hex, *choices, prompt_target, original_prompt, self
        )
        with self._lock:
            self._turns[owner] = result
        return result

    def check(self, permissions):
        with self._lock:
            if self._turns.get(permissions.owner) is not permissions:
                raise ImageToolValidationError(
                    "This Chat turn was superseded or its permissions were revoked.",
                    "revoked_permissions",
                )


@dataclass(frozen=True)
class ImageToolContext:
    """Server-created authority, captured once for one Chat turn.

    Source ownership and revision are checked again by the shared image service.
    No public/model DTO may construct this object from supplied owner/settings.
    """

    owner: tuple
    intent: str
    settings: Mapping
    session_id: str | None = None
    source_id: str | None = None
    mask_id: str | None = None
    revision: int | None = None
    edit_operations: tuple = ()
    process_operations: tuple = ()
    inspect_available: bool = False
    permissions: ChatToolPermissions | None = None

    def __post_init__(self):
        if not isinstance(self.owner, tuple) or not self.owner:
            raise ValueError("Image tools require an authenticated app owner.")
        if self.intent not in ("text", "preview", "run"):
            raise ValueError("Choose text, preview or run in the app.")
        if not isinstance(self.settings, Mapping):
            raise ValueError("Captured image settings must be an object.")
        if self.permissions is not None:
            if (
                not isinstance(self.permissions, ChatToolPermissions)
                or self.permissions.owner != self.owner
            ):
                raise ValueError("Chat permissions must belong to this app owner.")
            self.permissions.check()
        for value in (self.session_id, self.source_id, self.mask_id):
            if value is not None and (
                not isinstance(value, str) or not _OPAQUE_ID.fullmatch(value)
            ):
                raise ValueError("Image references must be opaque app IDs.")
        selected = self.source_id is not None
        if (selected and (self.session_id is None or self.revision is None)) or (
            not selected and (self.session_id is not None or self.revision is not None)
        ):
            raise ValueError("A selected source needs its session and revision.")
        if self.revision is not None and (type(self.revision) is not int or self.revision < 0):
            raise ValueError("Invalid selected image revision.")
        if self.mask_id is not None and not selected:
            raise ValueError("Select an image before selecting its mask.")
        edits, processes = tuple(self.edit_operations), tuple(self.process_operations)
        if set(edits) - set(EDIT_OPERATIONS) or set(processes) - set(PROCESS_OPERATIONS):
            raise ValueError("Unsupported selected image operation.")
        object.__setattr__(self, "settings", _freeze(self.settings))
        object.__setattr__(self, "edit_operations", edits)
        object.__setattr__(self, "process_operations", processes)

    def image_settings(self):
        """Private mutable copy for existing RF request adapters."""
        return _thaw(self.settings)


@dataclass(frozen=True)
class ImageToolRequest:
    call_id: str
    name: str
    arguments: Mapping
    context: ImageToolContext
    runtime_binding: str | None = None
    # Which of several requested images this is (generate_image "count"): 0 first.
    variation: int = 0

    @property
    def owner(self):
        return self.context.owner

    @property
    def intent(self):
        return self.context.intent

    @property
    def settings(self):
        return self.context.settings

    @property
    def session_id(self):
        return self.context.session_id

    @property
    def source_id(self):
        return self.context.source_id

    @property
    def mask_id(self):
        return self.arguments.get("mask_id")

    @property
    def revision(self):
        return self.context.revision


@dataclass(frozen=True)
class ImageToolContinuation:
    """Worker resumes the same job after leaving Chat compute and preparing."""

    request: ImageToolRequest
    pipeline: object
    resume: Callable[[Mapping], str]
    original_model: str
    original_vision: bool


def image_models(limit=16):
    """[(file name, family)] of installed image models Chat may pick by style."""
    try:
        from ruinedfooocus.server.routes.models import installed_items

        rows = installed_items(kind="checkpoints", media="images")
    except Exception:
        return []
    found = []
    for row in rows:
        family = str(row.get("family") or "unknown")
        if "DETR" in family.upper():  # A detector filed with the checkpoints.
            continue
        found.append((row["name"], family))
    return found[:limit]


# Chat models know "SDXL", not that these draw anime: gpt-oss used Anima for a photo.
ANIME_FAMILIES = ("anima", "illustrious", "noobai", "pony", "animagine")


def model_choice(name, family):
    """How a model is offered to the chat model: its name and family in one short
    value ("WAI-Illustrious-17 (SDXL)"), instead of the file name in an enum plus
    the same list again with families in a description (about 400 tokens for 16)."""
    anime = any(word in f"{name} {family}".casefold() for word in ANIME_FAMILIES)
    return f"{Path(name).stem} ({family}{', anime' if anime else ''})"


def chosen_model(value, models):
    """The file name a model choice stands for, or None."""
    for name, family in models:
        if value in (model_choice(name, family), name):
            return name
    return None


def _edit_only(name):
    """A file that only edits pictures (Qwen Image Edit): no text to image."""
    try:
        from ruinedfooocus.features.generation import comfy_templates

        return comfy_templates.edit_only(name)
    except Exception:
        return False


def generation_models():
    """The installed models generate_image may pick: not the edit-only ones."""
    return [(name, family) for name, family in image_models() if not _edit_only(name)]


def edit_models():
    """[(file name, family and edit kind)] of installed image models that edit an
    image natively, true instruction editors (an Image Edit template: MOSS, Qwen
    Edit, FLUX.2 Klein...) before style-reference ones (Krea 2 redraws the prompt in
    the source's style). Other models only redraw an image lightly (img2img)."""
    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.features.models.image_components import native_edit_supported

    found = []
    for name, family in image_models(limit=64):
        try:
            if not native_edit_supported(family, name):
                continue
            template = comfy_templates.edit_template_for(name)
            tags = (comfy_templates.template_index().get(template) or {}).get("tags") or ()
        except Exception:
            continue
        instruction = "Image Edit" in tags or template is None
        kind = "instruction edit" if instruction else "style reference: redraws, keeps style"
        found.append(((not instruction, _edit_cost(name, template)), name, f"{family}, {kind}"))
    found.sort(key=lambda row: row[0])
    return [(name, label) for _, name, label in found[:16]]


FAST_EDITORS = ("turbo", "lightning", "klein", "distill", "schnell")


def _edit_cost(name, template) -> float:
    """A rough cost for an edit, so the default editor is the quickest: the file's
    size, a quarter of it for a few-step model (turbo, distilled, or a template
    with a speed switch). On an RX 7900 XTX this orders Mage-Flow Turbo (13 s),
    Klein (23 s), Qwen Edit (30 s), MOSS (57 s), OmniGen2 (80 s), Boogu (162 s)."""
    from ruinedfooocus.app import state as shared
    from ruinedfooocus.features.generation import comfy_templates

    try:
        size = shared.models.get_file("checkpoints", name).stat().st_size / 2**30
    except Exception:
        size = 10.0
    from ruinedfooocus.features.image_editing.edit_tasks import is_base

    fast = any(word in name.lower() for word in FAST_EDITORS)
    try:
        fast = fast or bool(template and comfy_templates.fast_options(template))
    except Exception:
        pass
    if is_base(name):  # Tens of steps, whatever its family's quick models take.
        return size
    return size / 4 if fast else size


def _schema(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


_PROMPT = {"type": "string", "minLength": 1, "maxLength": MAX_PROMPT_CHARS}


MAX_IMAGE_COUNT = 4


_PICTURE = (
    r"picture|image|photo|drawing|картин|изображен|рисун|фото|зображен|малюн|bild|foto(?!s[ií]nt)|imagen|"
    r"dessin|immagine|obraz|zdjęci|imagem|afbeelding|resim|画像|写真|사진|그림|图|圖|照片"
)
_LOOK = re.compile(
    r"^\W*(?:please\s+)?(?:look|describe|what|who|where|how many|is|are|does|do you see|can you see|"
    r"tell me what|посмотри|опиши|что|кто|где|сколько|подивись|що|хто|де|скільки|schau|beschreib|was|"
    r"wer|wo|mira|qué|quién|regarde|décris|qui|guarda|descrivi|cosa|chi|spójrz|opisz|co|kto|olha|"
    r"descreva|o que|kijk|beschrijf|wat|wie|titta|beskriv|vad|bak|ne|kim)\b",
    re.I,
)
_MAKE = re.compile(
    r"\b(?:draw|paint|make|create|generate|render|edit|change|add|remove|turn|again|another|more|show|sketch|"
    r"illustrate|design|upscale|enlarge|brighter|darker|bigger|smaller|background|style)\b|покажи|фон|"
    r"стил|ярче|темнее|больше|яскрав|темніш|більш|ещё|еще|снова|"
    r"ще раз|нарису|рисуй|создай|"
    r"сделай|сгенерир|измени|добав|убери|намалю|малюй|створи|зроби|згенеру|зміни|додай|прибери|"
    r"zeichne|male|erstell|dibuja|crea|dessine|disegna|narysuj|stwórz|desenh|crie|teken|maak|rita|"
    r"skapa|çiz|描いて|作って|그려|만들어|画|畫|生成|"
    r"entfern|ersetz|\bmache?\b|enlève|supprime|ajoute|\brends\b|cré[eé]|\bhaz(?:me)?\b|\bquita|"
    r"\bpon\b|añade|elimina|rimuovi|aggiungi|faça|remova|adicione|verwijder|usuń|zrób|zmień|dodaj|"
    r"ta bort|lägg till|oluştur|kaldır|消して|지워|去掉|去除|制作|製作|做一",
    re.I,
)


def asks_about_picture(message) -> bool:
    """A question about the picture in the chat, not a request to make or change one."""
    text = str(message or "")
    return bool(_LOOK.search(text) and re.search(_PICTURE, text, re.I) and not _MAKE.search(text))


# Without the words for sound a small model got no audio tool, and said it had made the file.
_OTHER_MEDIA = (
    r"|video|видео|відео|3d|song|music|audio|speech|\bsound|read (?:it|this|that|out)|out loud|aloud|"
    r"voice ?over|песн|пісн|музык|музик|аудио|аудіо|озвуч|вслух|вголос|звук|musik|lied|vorles|"
    r"música|canción|musique|chanson|musica|canzone|音楽|音声|音频|音樂|音乐|음악|음성|muzyk|muziek|müzik|ses"
    r"(?:li| dosya)"
    r"|vidéo|vídeo|wideo|動画|视频|影片|視頻|영상|비디오|piosenk|노래|首歌|\blies\b.{0,30}\bvor\b|"
    r"voix haute|voz alta|alta voce|\blees\b.{0,30}\bvoor\b|na głos|läs upp|sesle oku|読み上げ|읽어|"
    r"读出来|朗读|讀出來|朗讀"
    r"|hintergrund|arrière-plan|\bfondo\b|sfondo|\bfundo\b|achtergrond|\btło\b|bakgrund|arka plan|"
    r"背景|배경"
)


def asks_for_media(message) -> bool:
    text = str(message or "")
    return bool(_MAKE.search(text) or re.search(_PICTURE + _OTHER_MEDIA, text, re.I))


_SEVERAL = re.compile(
    r"^\s*(?:two|three|four|2|3|4)\s+(?:different\s+|separate\s+)?"
    r"(?:photos?|images?|pictures?|shots?|versions?|variations?)\s*"
    r"(?:of\s+|showing\s+|depicting\s+|with\s+)?[:,]?\s*",
    re.I,
)


def single_image_prompt(prompt, count):
    """The prompt for each of several images: without a leading "two photos of"
    (Qwen4 wrote it beside count=2, and each picture showed two foxes)."""
    if count <= 1:
        return prompt
    trimmed = _SEVERAL.sub("", prompt or "", count=1)
    return trimmed if trimmed.strip() else prompt


def single_picture_request(message):
    """A picture of several subjects still requests just one file."""
    return bool(
        re.search(
            r"\b(?:a|an|one|single)\s+(?:picture|image|photo|drawing)\s+(?:of|with|showing)\s+"
            r"(?:two|three|four|[2-9])\b",
            message,
            re.I,
        )
        and not re.search(
            r"\b(?:another|each|separate|variations|versions|pictures|images|photos|copies|times)\b",
            message,
            re.I,
        )
    )


def image_tool_count(request):
    """How many images a generate_image call asked for (1 to MAX_IMAGE_COUNT)."""
    try:
        return max(1, min(MAX_IMAGE_COUNT, int(request.arguments.get("count") or 1)))
    except (TypeError, ValueError):
        return 1


def image_tool_schemas(context, capability):
    """Only the initialized template and this selected context expose tools."""
    if (
        not isinstance(context, ImageToolContext)
        or not isinstance(capability, Mapping)
        or capability.get("available") is not True
        or not capability.get("binding")
    ):
        return []
    policy = context.permissions
    if policy is not None:
        try:
            policy.check()
        except ImageToolValidationError:
            return []
    from ruinedfooocus.features.chat.chat_tools import IMAGE_TOOL

    tools = []
    if policy is not None and policy.update_create_prompt:
        tools.append(
            _schema(
                "propose_create_prompt",
                "Draft Create's prompt without making an image.",
                {"prompt": dict(_PROMPT)},
                ["prompt"],
            )
        )
    if context.intent == "text" or (policy is not None and not policy.enable_image_generation):
        return tools
    generate = deepcopy(IMAGE_TOOL)
    models = generation_models()
    if len(models) > 1:
        # Optional, so a model that leaves it out still calls the tool: the one
        # selected in Create is used then.
        generate["function"]["parameters"]["properties"]["model"] = {
            "type": "string",
            "enum": [model_choice(name, family) for name, family in models],
            "description": "The one that fits the style asked for (no anime model for a photo); "
            "omit when Create's own fits: "
            + str(Path(str(context.settings.get("base_model_name") or "")).stem),
        }
    generate["function"]["parameters"]["properties"]["count"] = {
        "type": "string",
        "enum": [str(n) for n in range(1, MAX_IMAGE_COUNT + 1)],
        "description": "Number of separate images requested. Omit for one picture, even with several subjects.",
    }
    tools.append(generate)
    if context.source_id is None:
        return tools
    source = {"type": "string", "enum": [context.source_id]}
    edits = tuple(
        value for value in context.edit_operations if value != "inpaint" or context.mask_id
    )
    if edits:
        properties = {
            "prompt": dict(_PROMPT),
            "source_id": source,
            "operation": {"type": "string", "enum": list(edits)},
        }
        if context.mask_id:
            properties["mask_id"] = {"type": ["string", "null"], "enum": [context.mask_id, None]}
        required = list(properties)
        editors = edit_models()
        if editors:
            # Optional, like generate_image's: without it an edit uses Create's model
            # when that edits by instruction, else the first one listed here.
            properties["model"] = {
                "type": "string",
                "enum": [model_choice(name, family) for name, family in editors],
                "description": "Optional, for operation edit.",
            }
        tools.append(
            _schema(
                "edit_image",
                "Edit the selected image, keeping what was not asked."
                + (" mask_id for inpaint, else null." if context.mask_id else ""),
                properties,
                required,
            )
        )
    if context.process_operations:
        tools.append(
            _schema(
                "process_image",
                "Apply an image utility to the selected image.",
                {
                    "source_id": source,
                    "operation": {"type": "string", "enum": list(context.process_operations)},
                },
                ["source_id", "operation"],
            )
        )
    if context.inspect_available:
        tools.append(
            _schema(
                "inspect_image",
                "Ask the vision reviewer about the selected image.",
                {
                    "source_id": source,
                    "question": dict(_PROMPT),
                },
                ["source_id", "question"],
            )
        )
    return tools


def _object_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ImageToolValidationError("Duplicate image tool argument.")
        result[key] = value
    return result


def validate_image_tool_call(call, context, capability, *, finish_reason="tool_calls"):
    """Reject incompatible/malformed calls before preparation or dispatch."""
    if finish_reason not in ("tool_calls", "stop"):
        raise ImageToolValidationError("The image tool call did not finish completely.")
    if not isinstance(call, Mapping) or set(call) - {"id", "type", "function"}:
        raise ImageToolValidationError("Expected one complete image tool call.")
    call_id, function = call.get("id"), call.get("function")
    if not isinstance(call_id, str) or not _OPAQUE_ID.fullmatch(call_id):
        raise ImageToolValidationError("The image tool call needs its original call ID.")
    if call.get("type", "function") != "function" or not isinstance(function, Mapping):
        raise ImageToolValidationError("Expected an image function call.")
    if set(function) != {"name", "arguments"}:
        raise ImageToolValidationError("Expected an image tool name and arguments.")
    schemas = {
        tool["function"]["name"]: tool["function"]["parameters"]
        for tool in image_tool_schemas(context, capability)
    }
    name, raw = function["name"], function["arguments"]
    if not isinstance(name, str) or name not in schemas:
        raise ImageToolValidationError("This image tool is unavailable for the selected context.")
    if not isinstance(raw, str) or _utf8_length(raw) > MAX_ARGUMENT_BYTES:
        raise ImageToolValidationError("Image tool arguments must be bounded JSON text.")
    try:
        arguments = json.loads(raw, object_pairs_hook=_object_pairs)
    except (ValueError, TypeError, RecursionError) as error:
        raise ImageToolValidationError("Malformed image tool arguments.") from error
    schema = schemas[name]
    if isinstance(arguments, dict) and "mask_id" not in schema["properties"]:
        if arguments.get("mask_id", "") in (None, "", "null"):
            arguments.pop("mask_id", None)  # "No mask" where none could be named anyway.
    if (
        not isinstance(arguments, dict)
        or set(arguments) - set(schema["properties"])
        or set(schema["required"]) - set(arguments)
    ):
        raise ImageToolValidationError("Unexpected or missing image tool fields.")
    for key, value in list(arguments.items()):
        field = schema["properties"][key]
        if key in ("count", "model") and "enum" in field and value not in field["enum"]:
            # Small slips in optional choices are fixed, not refused: a count of 2 as a
            # number, or a model named without its family (HauhauCS Gemma did both).
            value = arguments[key] = _closest_choice(value, field["enum"])
        nullable_mask = key == "mask_id" and value is None and None in field.get("enum", ())
        if (not isinstance(value, str) and not nullable_mask) or (
            "enum" in field and value not in field["enum"]
        ):
            raise ImageToolValidationError("Invalid selected image reference or operation.")
        if key in ("prompt", "question") and (
            not value.strip() or len(value) > MAX_PROMPT_CHARS or "\x00" in value
        ):
            raise ImageToolValidationError("The image tool needs a bounded nonempty instruction.")
        if key in ("prompt", "question"):
            _utf8_length(value)
    if (
        name == "edit_image"
        and arguments["operation"] == "inpaint"
        and arguments.get("mask_id") != context.mask_id
    ):
        raise ImageToolValidationError("Inpaint requires the currently selected owned mask.")
    if (
        name == "edit_image"
        and arguments["operation"] != "inpaint"
        and arguments.get("mask_id") is not None
    ):
        raise ImageToolValidationError("A mask is only valid for the selected inpaint operation.")
    if name == "generate_image":
        values = {
            key: _thaw(value)
            for key, value in context.settings.items()
            if key not in _SOURCE_FIELDS
        }
        context = replace(
            context, settings=values, session_id=None, source_id=None, mask_id=None, revision=None
        )
    if (
        name in ("generate_image", "edit_image", "propose_create_prompt")
        and context.permissions is not None
    ):
        policy = context.permissions
        if policy.prompt_target == "supplied" and not policy.rewrite_image_prompt:
            arguments["prompt"] = policy.original_prompt
    return ImageToolRequest(call_id, name, _freeze(arguments), context, capability.get("binding"))


def _closest_choice(value, choices):
    """The listed choice a near miss means, else the value unchanged (then refused)."""
    text = str(value).strip().casefold() if isinstance(value, (str, int)) else None
    if text is None or isinstance(value, bool):
        return value
    for choice in choices:
        name = str(choice).casefold()
        stem = name.rsplit(" (", 1)[0]
        if text in (name, stem) or Path(text).stem == stem:
            return choice
    return value


def check_tool_permissions(request):
    """Recheck before preparation, execution, retry and final publication."""
    if not isinstance(request, ImageToolRequest):
        raise ImageToolValidationError("A validated app image request is required.")
    policy = request.context.permissions
    if policy is not None:
        policy.check()
        allowed = (
            policy.update_create_prompt
            if request.name == "propose_create_prompt"
            else policy.enable_image_generation
        )
        if not allowed:
            raise ImageToolValidationError("This action is not permitted for this Chat turn.")
        if (
            request.name in ("generate_image", "edit_image", "propose_create_prompt")
            and policy.prompt_target == "supplied"
            and not policy.rewrite_image_prompt
            and request.arguments.get("prompt") != policy.original_prompt
        ):
            raise ImageToolValidationError(
                "The supplied image prompt cannot be rewritten for this turn."
            )
    if request.name != "propose_create_prompt" and request.intent == "text":
        raise ImageToolValidationError("Image generation is Off for this Chat turn.")


def prompt_tool_result(request):
    """A real prompt-only tool has no image preparation, compute or side effects."""
    check_tool_permissions(request)
    if request.name != "propose_create_prompt" or request.context.permissions is None:
        raise ImageToolValidationError("An authorized Create prompt proposal is required.")
    return {
        "status": "completed",
        "call_id": request.call_id,
        "name": request.name,
        "prompt_proposal": create_prompt_proposal(request),
    }


def create_prompt_proposal(request):
    """Optional draft candidate from the same validated action, never a second tool."""
    check_tool_permissions(request)
    policy = request.context.permissions
    if (
        policy is None
        or not policy.update_create_prompt
        or request.name not in ("generate_image", "edit_image", "propose_create_prompt")
    ):
        return None
    return {"prompt": request.arguments["prompt"], "turn_id": policy.turn_id}


class ImageToolCallBuffer:
    """Collect exactly one streamed call, preserving its original call ID."""

    def __init__(self):
        self.call = {"id": None, "type": "function", "function": {"name": None, "arguments": ""}}
        self.seen = False
        self.error = None

    def add(self, calls):
        if self.error or calls == []:
            return
        try:
            if not isinstance(calls, list) or len(calls) != 1:
                raise ImageToolValidationError("Only one image tool call is allowed per turn.")
            call = calls[0]
            if (
                not isinstance(call, Mapping)
                or set(call) - {"index", "id", "type", "function"}
                or type(call.get("index", 0)) is not int
                or call.get("index", 0) != 0
            ):
                raise ImageToolValidationError(
                    "Parallel or malformed image tool calls are unavailable."
                )
            self.seen = True
            if call.get("id") is not None:
                if self.call["id"] is not None and call["id"] != self.call["id"]:
                    raise ImageToolValidationError(
                        "The image tool call ID changed during streaming."
                    )
                self.call["id"] = call["id"]
            if call.get("type", "function") != "function":
                raise ImageToolValidationError("Expected an image function call.")
            function = call.get("function", {})
            if not isinstance(function, Mapping) or set(function) - {"name", "arguments"}:
                raise ImageToolValidationError("Malformed image tool function.")
            if function.get("name") is not None:
                if (
                    self.call["function"]["name"] is not None
                    and function["name"] != self.call["function"]["name"]
                ):
                    raise ImageToolValidationError("The image tool name changed during streaming.")
                self.call["function"]["name"] = function["name"]
            fragment = function.get("arguments", "")
            if fragment is None:
                fragment = ""
            if not isinstance(fragment, str):
                raise ImageToolValidationError("Image tool arguments must be JSON text.")
            self.call["function"]["arguments"] += fragment
            if _utf8_length(self.call["function"]["arguments"]) > MAX_ARGUMENT_BYTES:
                raise ImageToolValidationError("Image tool arguments exceed the limit.")
        except ImageToolValidationError as error:
            self.error = error

    def finish(self, context, capability, finish_reason, *, single_picture=False):
        if self.error:
            raise self.error
        request = validate_image_tool_call(
            self.call, context, capability, finish_reason=finish_reason
        )
        if single_picture and request.name == "generate_image" and "count" in request.arguments:
            arguments = dict(request.arguments)
            del arguments["count"]
            return replace(request, arguments=_freeze(arguments))
        return request


def image_tool_error(call_id, name, error, *, cancelled=False):
    return {
        "call_id": call_id,
        "name": name,
        "status": "cancelled" if cancelled else "error",
        "error": {
            "code": "cancelled" if cancelled else getattr(error, "code", "image_tool_failed"),
            "message": str(error),
        },
    }


def dispatch_image_tool(request, service, *, check_cancelled=None):
    """One typed terminal result; shared services own resource/history fences."""
    if not isinstance(request, ImageToolRequest):
        raise ImageToolValidationError("A validated app image request is required.")
    try:
        if check_cancelled:
            check_cancelled()
        check_tool_permissions(request)
        result = service(request)
        if not isinstance(result, Mapping) or result.get("status") not in (
            "preview",
            "completed",
            "cancelled",
            "error",
        ):
            raise RuntimeError("The image service returned no terminal result.")
        if result.get("call_id", request.call_id) != request.call_id:
            raise RuntimeError("The image service returned a mismatched call ID.")
        if check_cancelled:
            check_cancelled()
        check_tool_permissions(request)
        return {**result, "call_id": request.call_id, "name": request.name}
    except CancelledError as error:
        return image_tool_error(request.call_id, request.name, error, cancelled=True)
    except Exception as error:
        return image_tool_error(request.call_id, request.name, error)


def _public_metadata(value, key="", depth=0):
    if depth > 24:
        return None
    if isinstance(value, Mapping):
        return {
            name: _public_metadata(item, name, depth + 1)
            for name, item in value.items()
            if isinstance(name, str)
            and name not in ("path", "paths", "owner", "settings", "image_settings", "local_file")
            and not name.endswith(("_path", "_paths"))
        }
    if isinstance(value, (tuple, list)):
        return [_public_metadata(item, key, depth + 1) for item in value]
    if (
        isinstance(value, str)
        and "prompt" not in key
        and (re.match(r"^[A-Za-z]:[\\/]", value) or value.startswith(("/", "\\\\")))
    ):
        return "[local path omitted]"
    return value


def public_image_tool_result(result):
    """Return public DTOs; local files and app authority stay internal."""
    return {
        key: _public_metadata(result[key])
        if key in ("editor", "execution", "readiness")
        else result[key]
        for key in (
            "call_id",
            "name",
            "status",
            "editor",
            "execution",
            "readiness",
            "text",
            "error",
            "prompt_proposal",
        )
        if key in result
    }
