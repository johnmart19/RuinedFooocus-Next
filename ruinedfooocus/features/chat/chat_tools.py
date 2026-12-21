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
    "edit_image": (
        "edit_image and process_image change the selected image, keeping what was not "
        "asked; a supplied prompt with rewriting Off is used verbatim."
    ),
    "inspect_image": "inspect_image asks the vision reviewer; file names are not seeing.",
    "propose_create_prompt": (
        "propose_create_prompt only drafts Create's prompt, when a prompt is asked for."
    ),
}


def image_tool_guidance(names, picture=False) -> str:
    """The image-tool rules for the tools this turn offers; ``picture``: the chat has one."""
    names = set(names)
    parts = [_GUIDANCE_BASE]
    if names & {"edit_image", "process_image"}:
        parts.append(_GUIDANCE_PARTS["edit_image"])
    for name in ("inspect_image", "propose_create_prompt"):
        if name in names:
            parts.append(_GUIDANCE_PARTS[name])
    if picture and "inspect_image" not in names:
        # Without vision gpt-oss described a fox's "tail curled around its paws".
        parts.append(
            "You cannot see images. Asked what one shows, reply in one sentence that you "
            "cannot see it and quote the prompt it was made from."
        )
    return " ".join(parts)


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
