"""Every action RF offers to other programs and to Chat's model, and where: the local
Chat model's tools, MCP tools, the OpenAI-compatible API and the tool server. One
table, so Settings > API & Security shows the whole picture and the gaps."""

from __future__ import annotations

# name, what it does, Chat tool name, MCP tool name, API route (None: not there).
_ROWS = [
    ("chat", "Talk to an installed chat model", None, None, "POST /v1/chat/completions"),
    ("list_models", "List installed models", None, "list_models", "GET /v1/models"),
    (
        "generation_settings",
        "Styles, sizes and settings RF accepts",
        None,
        "generation_settings",
        "GET /v1/capabilities",
    ),
    (
        "generate_image",
        "Make an image from a prompt",
        "generate_image",
        "generate_image",
        "POST /v1/images/generations",
    ),
    (
        "edit_image",
        "Change a picture as a prompt says",
        "edit_image",
        "edit_image",
        "POST /v1/images/edits",
    ),
    (
        "process_image",
        "Image tools: upscale, remove background, restore faces...",
        "process_image",
        "process_image",
        "POST /v1/rf/tools/process_image",
    ),
    ("upscale_image", "Upscale a picture", None, "upscale_image", "POST /v1/images/upscale"),
    (
        "review_image",
        "Look at a picture and describe it or its issues",
        "inspect_image",
        "review_image",
        "POST /v1/images/review",
    ),
    (
        "propose_create_prompt",
        "Suggest a prompt for the Create page",
        "propose_create_prompt",
        None,
        None,
    ),
    (
        "list_media_models",
        "List video, 3D and audio models",
        None,
        "list_media_models",
        "POST /v1/rf/tools/list_media_models",
    ),
    (
        "generate_video",
        "Make a video",
        "generate_video",
        "generate_video",
        "POST /v1/rf/tools/generate_video",
    ),
    (
        "generate_3d",
        "Make a 3D model",
        "generate_3d",
        "generate_3d",
        "POST /v1/rf/tools/generate_3d",
    ),
    (
        "generate_audio",
        "Make music, sound or speech",
        "generate_audio",
        "generate_audio",
        "POST /v1/rf/tools/generate_audio",
    ),
]


def rows() -> list[dict]:
    """The table; a media tool is marked available only with an installed model."""
    from ruinedfooocus.features.chat import media_tools

    installed = {
        name: bool(media_tools.installed(media)) for name, media in media_tools.MEDIA_TOOLS.items()
    }
    out = []
    for name, what, chat, mcp, api in _ROWS:
        out.append(
            {
                "name": name,
                "what": what,
                "chat": chat,
                "mcp": mcp,
                "api": api,
                # A video, 3D or audio tool exists once a model for it is installed.
                "needs_model": name in installed and not installed[name],
            }
        )
    return out
