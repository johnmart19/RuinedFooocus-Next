"""Shared image-tool guidance for local chat and API clients."""

from ruinedfooocus.features.chat.image_tool_requests import (
    ChatPermissionSession,
    ChatToolPermissions,
    ImageToolCallBuffer,
    ImageToolContext,
    ImageToolContinuation,
    ImageToolRequest,
    ImageToolValidationError,
    check_tool_permissions,
    create_prompt_proposal,
    dispatch_image_tool,
    image_tool_error,
    image_tool_schemas,
    public_image_tool_result,
    prompt_tool_result,
    validate_image_tool_call,
)

__all__ = [
    "IMAGE_TOOL",
    "IMAGE_TOOL_GUIDANCE",
    "ChatPermissionSession",
    "ChatToolPermissions",
    "ImageToolCallBuffer",
    "ImageToolContext",
    "ImageToolContinuation",
    "ImageToolRequest",
    "ImageToolValidationError",
    "check_tool_permissions",
    "create_prompt_proposal",
    "dispatch_image_tool",
    "image_tool_error",
    "image_tool_guidance",
    "image_tool_schemas",
    "prompt_tool_result",
    "public_image_tool_result",
    "validate_image_tool_call",
]

IMAGE_TOOL_GUIDANCE = (
    "Preserve the selected assistant's identity, voice and system instructions. "
    "These rules govern the optional image tools; they do not redefine your persona. "
    "Use an image tool only when the current user request asks you to create, draw, "
    "edit or regenerate an image. A new generation uses the current request; "
    "do not carry subjects, details or prompts from earlier generations into it. "
    "An image reference is used only when the app or client explicitly supplies one. "
    "For an explicit follow-up, preserve the selected reference's unchanged details. "
    "Keep every explicitly requested medium, style, subject attribute, color, count, "
    "spatial relation, exclusion and literal quoted text in the visual prompt. "
    "Do not silently omit or replace them. "
    "Answer greetings, questions, stories, descriptions, critique and explicit "
    "prompt-only requests in text. An earlier generation request or "
    "review does not authorize another image. For an authorized image request, call "
    "one suitable tool without asking for extra confirmation, once: for several "
    "images give generate_image a count instead of calling it again. Use generate_image for a new image; "
    "use edit_image or process_image only for the currently selected image ID. "
    "The app owns Preview/Run, settings, resources, size, negative prompt, denoise "
    "and LoRAs; never invent or override them. inspect_image requires a real "
    "compatible vision reviewer; filenames and metadata are not visual observation. "
    "Never claim an image was generated or edited without calling the tool."
    " The app captures three independent permissions. Never infer permission from "
    "conversation history or tool arguments. When an existing visual prompt is "
    "supplied and rewriting is Off, preserve it verbatim. For a new request, "
    "construct a concise visual prompt from only the current image request; do "
    "not copy unrelated conversational prose. propose_create_prompt updates only "
    "a Create prompt proposal and never generates an image. Use it only when "
    "the current request asks for a prompt, and it is offered by the app."
)

# The same rules in parts, so a turn carries only the parts for the tools it offers
# (a turn without a selected image has no edit or process tool, and so on).
_GUIDANCE_BASE = (
    "Preserve the selected assistant's identity, voice and system instructions. "
    "These rules govern the optional image tools; they do not redefine your persona. "
    "Use an image tool only when the current user request asks you to create, draw, "
    "edit or regenerate an image. A new generation uses the current request; "
    "do not carry subjects, details or prompts from earlier generations into it. "
    "Keep every explicitly requested medium, style, subject attribute, color, count, "
    "spatial relation, exclusion and literal quoted text in the visual prompt. "
    "Do not silently omit or replace them. "
    "Answer greetings, questions, stories, descriptions, critique and explicit "
    "prompt-only requests in text. An earlier generation request or "
    "review does not authorize another image. For an authorized image request, call "
    "one suitable tool without asking for extra confirmation, once: for several "
    "images or variations give generate_image a count instead of calling it again. "
    "The app reviews each result itself and, with Review rounds on, regenerates it "
    "from an improved prompt; never claim you can make only one image or cannot "
    "retry. "
    "The app owns Preview/Run, settings, resources, size, negative prompt, denoise "
    "and LoRAs; never invent or override them. "
    "Never claim an image was generated or edited without calling the tool. "
    "Never infer permission from conversation history or tool arguments. "
    "For a new request, construct a concise visual prompt from only the current "
    "image request; do not copy unrelated conversational prose."
)
_GUIDANCE_PARTS = {
    "edit_image": (
        "Use generate_image for a new image; use edit_image or process_image only for "
        "the currently selected image ID. An image reference is used only when the app "
        "or client explicitly supplies one. For an explicit follow-up, preserve the "
        "selected reference's unchanged details. When an existing visual prompt is "
        "supplied and rewriting is Off, preserve it verbatim."
    ),
    "inspect_image": (
        "inspect_image requires a real compatible vision reviewer; filenames and "
        "metadata are not visual observation."
    ),
    "propose_create_prompt": (
        "propose_create_prompt updates only a Create prompt proposal and never "
        "generates an image. Use it only when the current request asks for a prompt."
    ),
}


def image_tool_guidance(names) -> str:
    """The image-tool rules for the tools this turn offers."""
    names = set(names)
    parts = [_GUIDANCE_BASE]
    if names & {"edit_image", "process_image"}:
        parts.append(_GUIDANCE_PARTS["edit_image"])
    for name in ("inspect_image", "propose_create_prompt"):
        if name in names:
            parts.append(_GUIDANCE_PARTS[name])
    return " ".join(parts)


IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "generate_image",
        "description": "Generate a new image from the current request and captured settings. Never reuse a selected source or old image history.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 12000,
                    "description": "Visual description of the requested image",
                }
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
}
