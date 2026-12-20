"""Rewrite a prompt with a local chat model and a rewrite preset, safely.

The model may not invent LoRAs, wildcards or other prompt syntax, nor change
quoted text the image must show; those are kept from the original.
"""

import re

from ruinedfooocus.features.prompting.prompt_resources import RESOURCE

# Apostrophes inside words belong to prose, including inside single-quoted text.
REWRITE_LITERALS = re.compile(
    r'<[^<>]*>|__[^\n]*?__|"(?:\\.|[^"\\])*"|'
    r"“[^”]*”|«[^»]*»|(?<!\w)'(?:\\.|[^'\\]|(?<=\w)'(?=\w))*'(?!\w)"
)

# Prompt syntax a small model may copy from a preset's own instructions
# ("Preserve __wildcards__, [a|b] ...") instead of from the user's prompt.
PROMPT_SYNTAX = re.compile(r"__[^\s_][^\n]*?__|\[[^\[\]\n|]*\|[^\[\]\n]*\]")
TAG_OR_GROUP = re.compile(r"</?[A-Za-z][^<>\n]*>|\[[^\[\]\n]*\]")
# Midjourney parameters (--ar 16:9, --v 5): small models add them, no RF model reads them.
CLI_FLAG = re.compile(r"(?<!\S)--[a-z][\w-]*(?:[ \t]+(?!--)[^\s,]+)?", re.IGNORECASE)


def _tidy(text):
    """Empty comma segments and dangling punctuation left by removed parts."""
    lines = []
    for line in text.splitlines():
        parts = [part.strip(" \t.:;") for part in line.split(",")]
        lines.append(", ".join(part for part in parts if re.search(r"\w", part)))
    return "\n".join(line for line in lines if line).strip()


def safe_rewrite(original, proposed):
    """The proposed rewrite with invented syntax removed; ValueError when unusable."""
    supplied = list(dict.fromkeys(match.group() for match in RESOURCE.finditer(original)))
    proposed = RESOURCE.sub(
        lambda match: match.group() if match.group() in supplied else "", proposed
    )
    written = {match.group() for match in PROMPT_SYNTAX.finditer(original)}
    invented = PROMPT_SYNTAX.sub(
        lambda match: match.group() if match.group() in written else "", proposed
    )
    # Any other tag or bracket group the original did not have is model output
    # copied from instructions, not part of a picture description.
    invented = TAG_OR_GROUP.sub(
        lambda match: match.group() if match.group() in original else "", invented
    )
    flags = CLI_FLAG.sub(lambda match: match.group() if match.group() in original else "", invented)
    if flags != invented:
        invented = _tidy(flags)
    if invented != proposed:
        lines = [line.strip(" \t,;:") for line in invented.splitlines()]
        proposed = "\n".join(line for line in lines if re.search(r"\w", line))
        proposed = re.sub(r"[ \t]{2,}", " ", proposed).strip()
    missing = []
    for match in REWRITE_LITERALS.finditer(original):
        literal = match.group()
        if literal in proposed:
            continue
        if literal.startswith(("<", "__")):
            missing.append(literal)
        else:
            raise ValueError("The rewrite changed quoted text. Your original prompt is preserved.")
    missing.extend(value for value in supplied if value not in proposed and value not in missing)
    result = " ".join([proposed.rstrip(), *missing]) if missing else proposed
    if not result.strip():
        raise ValueError("The rewrite is empty. Your original prompt is preserved.")
    return result


def preset_path(name):
    """The rewrite preset file for a preset's name or path."""
    from ruinedfooocus.features.prompting.presets import rewrite_presets

    for label, path in rewrite_presets():
        if name in (label, path):
            return path
    return None


def rewrite(prompt, preset):
    """Rewrite with the preset's instructions; ValueError explains a failure."""
    from ruinedfooocus.features.prompting.local_model import run_prompt

    if not (prompt or "").strip():
        raise ValueError("Enter a prompt before rewriting it.")
    path = preset_path(preset)
    if path is None:
        raise ValueError("Choose a rewrite preset first.")
    try:
        proposed = run_prompt(prompt, path)
    except RuntimeError as error:
        detail = " ".join(str(error).split())[:240]
        raise ValueError(
            "The prompt could not be rewritten. Choose or download a model in Chat, "
            "then try again. " + detail
        ) from error
    result = safe_rewrite(prompt, proposed)
    if result.strip() == prompt.strip() and proposed.strip() != prompt.strip():
        raise ValueError(
            "The model suggested nothing usable for this preset. Your prompt is unchanged; "
            "try again or choose a larger model in Chat."
        )
    if result.strip() == prompt.strip():
        # The chat runtime returns the prompt itself when it cannot run a model.
        raise ValueError(
            "The rewrite returned your prompt unchanged. Choose or download a model in "
            "Chat, then try again."
        )
    return result
