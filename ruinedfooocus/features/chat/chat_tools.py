"""Shared image-tool guidance for local chat and API clients."""

import json
import re

from ruinedfooocus.features.chat.image_tool_requests import (
    ChatPermissionSession,
    ChatToolPermissions,
    ImageToolContext,
    ImageToolContinuation,
    ImageToolRequest,
    asks_for_media,
    check_tool_permissions,
    create_prompt_proposal,
    dispatch_image_tool,
    image_tool_error,
    public_image_tool_result,
    prompt_tool_result,
    validate_image_tool_call,
)

__all__ = [
    "IMAGE_TOOL",
    "ChatPermissionSession",
    "ChatToolPermissions",
    "ImageToolContext",
    "ImageToolContinuation",
    "ImageToolRequest",
    "check_tool_permissions",
    "create_prompt_proposal",
    "dispatch_image_tool",
    "image_tool_error",
    "image_tool_guidance",
    "prompt_tool_result",
    "public_image_tool_result",
    "small_model_action",
    "validate_image_tool_call",
    "written_call",
]

# Every word here is sent with every turn that offers the tools (cached after the
# first), so each rule is said once, as briefly as models still follow it.
_GUIDANCE_BASE = (
    "Image tools: use one only when the current message asks to make, draw, edit or "
    "redo an image; answer anything else in text. Prompt: concise, from this request "
    "only, keeping every asked style, colour, count, position, exclusion and quoted "
    "text. Call once without asking; for several images set count and describe one "
    'image in the prompt (never "two photos"). The app sets '
    "size and settings, reviews results and retries, so never say you cannot. Never "
    "claim an image was made without the tool."
)
# The same rules in parts, so a turn carries only the parts for the tools it offers
# (a turn without a selected image has no edit or process tool, and so on).
_GUIDANCE_PARTS = {
    "edit_image": "edit_image changes content or extends the frame. Keep unrelated details.",
    "process_image": "process_image runs a listed utility without rewriting the picture.",
    "inspect_image": "inspect_image asks the vision reviewer; file names are not seeing.",
    "propose_create_prompt": (
        "propose_create_prompt only drafts Create's prompt, when a prompt is asked for."
    ),
}


def image_tool_guidance(names, picture=False) -> str:
    """The image-tool rules for the tools this turn offers; ``picture``: the chat has one."""
    names = set(names)
    parts = [_GUIDANCE_BASE] if "generate_image" in names else []
    if names & {"edit_image", "process_image"}:
        parts.append("A supplied prompt with rewriting Off is used verbatim.")
    for name in ("edit_image", "process_image", "inspect_image", "propose_create_prompt"):
        if name in names:
            parts.append(_GUIDANCE_PARTS[name])
    if picture and "inspect_image" not in names:
        # Without vision gpt-oss described a fox's "tail curled around its paws".
        parts.append(
            "You cannot see images. Asked what one shows, reply in one sentence that you "
            "cannot see it and quote the prompt it was made from."
        )
    return " ".join(parts)


# Only narrow a clear request. In particular a subject like "a music video poster"
# and a follow-up like "another one" need the ordinary model decision.
_POLITE = r"^\s*(?:(?:can|could|would) you\s+)?(?:please[,\s]+)?"
_CREATE = r"(?:make|create|generate|produce|render)\s+(?:(?:me|a|an|the|short|new)\s+)*"
# The medium itself, not a picture named after it: "a video game character", "a music box".
_ITSELF = (
    r"(?=\s*(?:$|[.,!?:;\n]|(?:of|about|with|without|for|from|in|on|at|to|where|that|which|showing|"
    r"featuring|using|based|с|со|о|об|про|где|из|в|на|для|з|зі|із|де|у)\b))"
)
_DIRECT = {
    "generate_video": re.compile(
        _POLITE
        + r"(?:"
        + _CREATE
        + r"(?:music video|video|clip|animation)"
        + _ITSELF
        + r"|animate\b|"
        r"(?:(?:создай|сделай|сгенерируй)\s+видео|(?:створи|зроби|згенеруй)\s+відео)"
        + _ITSELF
        + r")",
        re.I,
    ),
    "generate_audio": re.compile(
        _POLITE + r"(?:" + _CREATE + r"(?:audio|speech|music|song|podcast)" + _ITSELF + r"|"
        r"(?:read (?:this |it )?(?:aloud|out loud)|narrate|озвучь?|прочитай (?:вслух|вголос))\b)",
        re.I,
    ),
    "process_image": re.compile(
        _POLITE
        + r"(?:upscale|remove (?:the )?background(?! (?:noise|music|sound|audio))|increase (?:the )?resolution|"
        r"(?:увеличь|повысь) разрешение|збільш роздільну здатність|(?:удали|прибери) фон)\b",
        re.I,
    ),
}


def written_call(text):
    """Whether a whole answer is a tool call typed as text, for a tool that does not exist:
    Gemma 4 wrote {"action": "dalle.text2im", "action_input": ...} about once in twelve."""
    body = re.sub(r"^```\w*\s*|\s*```$", "", str(text or "").strip())
    if re.match(r"<(?:audio|video|img)\b[^>]*\bsrc=|!\[[^\]]*\]\(", body, re.I):
        return True  # Or the file it says it made.
    if not body.startswith("{"):
        return False
    try:
        call = json.loads(body)
    except ValueError:
        return False
    return bool({"action", "name", "tool", "function", "tool_name"} & set(call)) and bool(
        {"action_input", "arguments", "parameters", "input", "args", "tool_input"} & set(call)
    )


def small_model_action(message):
    """Return a clear action, 'text' for no media, or None to leave the choice open."""
    text = str(message or "")
    if re.search(r"\b(?:then|also|and|or|затем|потом|потім|и|та)\b", text, re.I):
        if asks_for_media(text) or any(pattern.search(text) for pattern in _DIRECT.values()):
            return None
    if re.match(_POLITE + r"(?:translate|переведи|переклади)\b", text, re.I):
        # Translation is text unless speech or another action was explicitly requested.
        if not re.search(r"\b(?:aloud|audio|voice|speak|read|озвучь?|вслух|вголос)\b", text, re.I):
            return "text"
    for name, pattern in _DIRECT.items():
        if pattern.search(text):
            if name == "process_image" and re.search(r"\b(?:video|clip|видео|відео)\b", text, re.I):
                return None
            if re.search(
                r"\b(?:poster|cover|thumbnail|lyrics|script|prompt|logo|art)\b", text, re.I
            ):
                return None
            return name
    return None if asks_for_media(text) else "text"


IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "generate_image",
        "description": "Make a new image from the current request.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 12000,
                    "description": "Visual description",
                }
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
}
