"""How much of the loaded model's context a chat turn uses, and compaction.

Local models run with 4K to 128K contexts. Each turn reports its prompt in parts
(system, memories, summary, tools, messages) counted with the model's own tokenizer,
so the page can show the meter and compact the conversation before it overflows.
"""

import copy
import re

# Characters per token when no model is loaded to count with.
CHARS_PER_TOKEN = 3.5
# The reply until its first text arrives.
THINKING_MARK = "🤔"
# "MEMORY: fact", "MEMORY UPDATE ab12cd: text", "MEMORY DELETE ab12cd".
MEMORY_LINE = re.compile(r"^\s*MEMORY\b[ \t]*(.+)$", re.M | re.I)


def _client(llm):
    """The llama-server client behind a profiled client."""
    return getattr(llm, "client", None) or llm


def count_tokens(llm, text) -> int:
    text = str(text or "")
    if not text:
        return 0
    try:
        return int(_client(llm).count_tokens(text))
    except Exception:
        return int(len(text) / CHARS_PER_TOKEN) + 1


def context_size(llm) -> int | None:
    snapshot = getattr(_client(llm), "runtime_snapshot", None) or {}
    try:
        return int((snapshot.get("effective") or {}).get("context")) or None
    except (TypeError, ValueError):
        return None


def without_oldest_exchange(chat):
    """The chat without its oldest question and all that answered it: a tool call left
    without its result, or the reverse, is refused by chat templates. None when only the
    last question is there."""
    first = next((i for i, m in enumerate(chat) if m.get("role") != "system"), len(chat))
    following = next((i for i, m in enumerate(chat) if i > first and m.get("role") == "user"), None)
    return None if following is None else [*chat[:first], *chat[following:]]


def shortened(chat, error):
    """The messages to try next after llama-server refused them as too long (a client that
    does not compact): without the oldest exchange. Any other error is raised again."""
    if "exceed_context_size" not in str(error):
        raise error
    shorter = without_oldest_exchange(chat)
    if shorter is None:
        from ruinedfooocus.core.translation_manager import localize

        raise ValueError(
            localize(
                "The context is full. Start a new chat, or choose a larger context window in "
                "Settings."
            )
        ) from error
    print("[Chat] Too long for the context: dropped the oldest exchange.")
    return shorter


def running_context(llm, values) -> int:
    """The context the loaded model runs with. The setting is 0 for Auto, so it says
    nothing about the room there is."""
    return context_size(llm) or int(values.get("llm_n_ctx") or 0) or 8192


def usage(llm, total, cached=0, parts=None, reply=0) -> dict:
    """The turn's prompt in parts. ``total`` is llama.cpp's own prompt count; the
    conversation is what the other parts leave of it."""
    counted = {name: count_tokens(llm, text) for name, text in (parts or {}).items() if text}
    known = sum(counted.values())
    total = int(total or 0) or known
    context = context_size(llm)
    result = {
        "context": context,
        "prompt": total,
        "cached": int(cached or 0),
        "reply": int(reply or 0),
        "parts": {**counted, "messages": max(0, total - known)},
    }
    if context:
        result["free"] = max(0, context - total - int(reply or 0))
    return result


def transcript(history) -> str:
    """The conversation as text for the summary."""
    lines = []
    for message in history:
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
        content = re.sub(r"<think>.*?</think>", "", str(content or ""), flags=re.S)
        content = re.sub(r"!\[[^\]]*\]\([^)]*\)", "[image]", content)
        content = re.sub(r"\[\[rf-job:-?\d+\]\]", "[media job]", content).strip()
        if content:
            lines.append(f"{message.get('role', 'user').upper()}: {content}")
    return "\n\n".join(lines)


# A chat far longer than the context is read in this many parts at most, the newest ones.
MAX_COMPACTION_PARTS = 16
# What a chat template puts around two messages.
_TEMPLATE_TOKENS = 96


def _leading_part(text, room, count) -> str:
    """The longest beginning of ``text`` within ``room`` tokens, cut between messages, else
    between words. Counted, not guessed: a Chinese character is about one token, an English
    one a quarter of it."""
    total = count(text)
    if total <= room:
        return text
    size = max(1, int(len(text) * room / total))
    while size > 1 and count(text[:size]) > room:
        size = int(size * 0.85)
    for mark in ("\n\n", "\n", " "):
        cut = text.rfind(mark, size // 2, size)
        if cut > 0:
            return text[: cut + len(mark)]
    return text[:size]


def compaction_parts(text, room, count) -> list[str]:
    """``text`` in parts of ``room`` tokens at most."""
    parts = []
    while text:
        part = _leading_part(text, room, count)
        parts.append(part)
        text = text[len(part) :]
    return parts[-MAX_COMPACTION_PARTS:]


def compaction_room(request, context, count) -> int:
    """Tokens the conversation may take in ``request``, one made without any."""
    used = sum(count(message["content"]) for message in request["messages"])
    return max(256, (context or 8192) - request["max_tokens"] - used - _TEMPLATE_TOKENS)


def _reply_room(context) -> int:
    return max(256, min(1200, (context or 8192) // 6))


def _asked_below(text, asked, context) -> dict:
    """``text`` first and the same in each request about it: llama.cpp reads it once."""
    return {
        "messages": [
            {"role": "system", "content": "You write concise, faithful conversation summaries."},
            {"role": "user", "content": text + "\n\n---\n" + asked},
        ],
        "max_tokens": _reply_room(context),
        "temperature": 0.3,
    }


def compaction_request(text, context) -> dict:
    """The request that summarizes ``text``, a conversation or a part of it."""
    # With the list of facts first, LFM3 1.7B kept 70 of 72 facts from twelve chats full of
    # other talk; asked for a summary that keeps names, numbers and decisions, 31.
    return _asked_below(
        text,
        "Summarize the conversation above so it can continue without it. First a list headed "
        "'Facts:', one short line for every name, number, date, place, preference, decision and "
        "thing that the user stated, even if said only once. Then, in a few sentences, what was "
        "asked and made (images, files, their prompts) and what is still open. Plain text, at "
        f"most {_reply_room(context) * 3 // 5} words, no preamble.",
        context,
    )


def memory_request(text, context, notes="", consolidate=False) -> dict:
    """The request that keeps the user's notes current from ``text``. Asked for together with
    the summary, a small model wrote the saved notes into the summary."""
    asked = (
        "Keep memory current from the conversation above, one line each, only for lasting facts "
        "the user stated about themselves or their work (never your answers, and never what "
        "they asked for in this chat, such as a story or a picture); write no MEMORY "
        "line when there is none: 'MEMORY [category]: <new fact>' with "
        "category user (who they are), preference (how they want answers), project "
        "(ongoing work) or reference (things to look up); 'MEMORY UPDATE <id>: "
        "<corrected text>' for a listed one that changed; 'MEMORY DELETE <id>' for "
        "one the user asked to forget. No line for what is listed and still true."
    )
    if consolidate:
        # The notes loaded every turn no longer fit their share of the context.
        asked += (
            " Memory is over its budget: also merge related user and preference "
            "notes into fewer, shorter ones (MEMORY UPDATE one, MEMORY DELETE the "
            "rest) without losing a fact."
        )
    return _asked_below(text, asked + ("\n\n" + notes if notes else ""), context)


def parse_compaction(text) -> tuple[str, list[str]]:
    """(summary, memory lines) from the summary reply."""
    text = strip_thinking(text)
    found = [line.strip().lstrip(":").strip() for line in MEMORY_LINE.findall(text)]
    found = [line for line in found if line]
    summary = MEMORY_LINE.sub("", text).strip()
    return summary, found


def strip_thinking(text) -> str:
    """The answer without its thinking: a <think> block, or everything before a lone
    </think> (templates that open the block in the prompt, as Qwen's do)."""
    text = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.S)
    return text.rsplit("</think>", 1)[-1].strip()


def system_prompt(base, memories="", summary="") -> str:
    """The system prompt with memories and the summary of earlier messages: one
    system message, since several templates refuse a system message mid-chat."""
    parts = [str(base or "").strip()]
    if memories:
        parts.append(memories)
    if summary:
        parts.append(
            "Summary of the earlier conversation (older messages were compacted):\n" + summary
        )
    return "\n\n".join(part for part in parts if part)


# At this context or less the image tools leave out their optional model lists (16
# image models, 6 editors): Create's model and the quickest editor are used. At 4K
# the tools took 1,583 tokens, two fifths of the context.
LEAN_TOOLS_CONTEXT = 8192


def lean_tools(tools, context):
    if not tools or not context or context > LEAN_TOOLS_CONTEXT:
        return tools
    lean = copy.deepcopy(tools)
    for tool in lean:
        properties = tool["function"]["parameters"].get("properties", {})
        if tool["function"]["name"] in ("generate_image", "edit_image"):
            properties.pop("model", None)
            required = tool["function"]["parameters"].get("required")
            if isinstance(required, list) and "model" in required:
                required.remove("model")
    return lean


_SYMBOL_RUN = re.compile(r"[^\w\s.,;:!?'\"()\[\]-]{40,}")


def only_repeats(text, size=900, window=3000, piece=60):
    """Whether a text has come to nothing but one passage over and over: its last ``size``
    characters, or three rounds of a longer passage. Thoughts often come back to a draft, a
    table or a line of code; that is no loop."""
    tail = text[-window:]
    before = tail.rfind(tail[-piece:], 0, len(tail) - 1) if len(tail) >= size else -1
    if before < 0:
        return False
    period = len(tail) - piece - before
    length = max(size, 3 * period)
    return len(tail) >= length and tail[period - length :] == tail[-length:-period]


# What rules, table borders and boxes are drawn with ("-----", "|-----|", "\u250c\u2500\u2500\u2500\u2510").
_LINE_MARK = r"[-=_~*+.#|:\u00b7\u2022\u2026\u2013\u2014\u2500-\u259f]"
_RULE_END = re.compile(rf"(?:{_LINE_MARK}|\s)+\Z")
_DRAWN = re.compile(rf"{_LINE_MARK}{{20}}")
# Longer than any rule or table border on a line: then it is a loop.
RULE_LENGTH = 400


def loop_start(text, window=1500, piece=60, times=3):
    """Where a reply began looping, or None: a long run of emoji or symbols, or the
    same passage of ``piece`` characters coming back ``times`` times at the end."""
    for run in _SYMBOL_RUN.finditer(text[-window:]):
        if len(run[0]) >= RULE_LENGTH or not re.fullmatch(rf"{_LINE_MARK}+", run[0]):
            return len(text) - min(window, len(text)) + run.start()
    if len(text) < piece * 2:
        return None
    tail = text[-piece:]
    if (rule := _RULE_END.search(text[-window:])) and len(rule[0]) >= piece:
        # A drawn line: the same mark over and over is what it is made of.
        if len(rule[0]) < RULE_LENGTH:
            return None
    recent = text[-window:]
    found, at = [], recent.find(tail)
    while at != -1:  # Overlapping matches count: a loop is often shorter than piece.
        found.append(at)
        at = recent.find(tail, at + 1)
    if len(found) < times:
        return None
    # The repeat's period, and where the repeating began: keep exactly one copy.
    period = found[-1] - found[-2]
    start = len(text) - 1 - period
    while start >= 0 and text[start] == text[start + period]:
        start -= 1
    if _DRAWN.search(tail) and len(text) - 1 - start < 2 * period + piece:
        return None  # Borders of a table around rows that differ.
    cut = start + 1 + period
    end = max(text.rfind(mark, 0, cut + 2) for mark in (". ", "! ", "? ", ".\n", "!\n", "?\n"))
    return end + 1 if end > 0 and cut - end < 300 else cut
