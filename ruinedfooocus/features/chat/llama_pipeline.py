"""Chat's pipeline: loads the model in llama.cpp and runs one turn with its tools."""

from collections.abc import Mapping
from concurrent.futures import CancelledError
from copy import deepcopy
import dataclasses
import gc
import json
from pathlib import Path
import re
import sys

import comfy.model_management as model_management
import ruinedfooocus.app.async_worker as worker
import ruinedfooocus.app.state as shared
from ruinedfooocus.app.resource_lifecycle import chat_operation, service_pipeline
from ruinedfooocus.app.state import path_manager, settings
from ruinedfooocus.backends.llama.llama_server import Server as NativeServer
from ruinedfooocus.core.util import TimeIt
from ruinedfooocus.features.chat import context_usage, media_tools, memories
from ruinedfooocus.features.chat.chat_tools import (
    image_tool_guidance,
    small_model_action,
    written_call,
)
from ruinedfooocus.features.chat.image_tool_requests import (
    ImageToolCallBuffer,
    ImageToolContinuation,
    ImageToolValidationError,
    asks_about_picture,
    asks_for_media,
    check_tool_permissions,
    image_tool_count,
    image_tool_error,
    image_tool_schemas,
    prompt_tool_result,
    single_image_prompt,
    single_picture_request,
)
from ruinedfooocus.features.chat.llama_models import default_model, resolve_model
from ruinedfooocus.features.chat.llama_vision import (
    attach_image,
    attach_reviewer_observation,
    check_image_size,
    image_tool_history,
    projector_path,
    projector_setting,
    remember_image,
    request_text,
    reader_file,
    requested_vision,
    review_messages,
    transient_vision_messages,
    verified_projector,
)
from ruinedfooocus.features.chat.model_profiles import (
    ProfiledChatClient,
    chat_load_profile,
    embedded_reasoning_template,
    least_thinking,
    model_parameters,
)
from ruinedfooocus.packaging.backend_preferences import force_cpu_for_auxiliary


def clean_rewrite(text):
    """Remove an echoed example label or wrapping quotes around a rewritten prompt."""
    # Typographic hyphens/spaces (common in gpt-oss output) tokenize poorly in image models.
    text = re.sub(r"[‐‑‒–−]", "-", text or "").replace(" ", " ").replace(" ", " ")
    # Reasoning is not part of the prompt, whether the server split it out or not.
    text = re.sub(r"<(think|thinking)>.*?(?:</\1>|$)", "", text, flags=re.S)
    text = re.sub(r"^.*?</(?:think|thinking)>", "", text, flags=re.S)
    text = re.sub(r"^\s*(?:output|prompt|rewritten prompt)\s*:\s*", "", text, flags=re.I).strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def restore_tags(original, rewritten):
    """Re-append LoRA/style tags a model dropped, so a rewrite never disables them."""
    missing = [
        tag
        for tag in dict.fromkeys(re.findall(r"<(?:lora|style):[^<>]+>", original, flags=re.I))
        if tag not in rewritten
    ]
    return " ".join([rewritten.rstrip(" ,"), *missing]) if missing else rewritten


@chat_operation
def run_llama(
    system_file, prompt, *, instruction=None, write=0, check_cancelled=None, prepared=None
):
    """The chat model's rewrite of a prompt, or with ``write`` (the most tokens) its own text;
    a failure then raises RuntimeError, while a rewrite falls back to the prompt."""

    if prepared is None:
        raise ValueError("Prompt helper preparation is required before compute admission")
    system = re.match(r"system:.*\n\n", prompt, flags=re.I)
    if instruction is not None:
        system_prompt = instruction
    elif system is not None:  # Llama system-prompt provided in the ui-prompt
        system_prompt = re.sub(r"^[^:]*: *", "", system.group(0), flags=re.M | re.I)
        # Only the leading system line goes; the rest of the prompt is the user's.
        prompt = prompt[system.end() :]
    else:
        try:
            with open(system_file, encoding="utf-8") as file:
                file.readline()  # The preset's name.
                system_prompt = file.read().strip()
        except Exception:
            print(f"LLAMA ERROR: Could not open file {system_file}")
            return prompt

    llama = pipeline()
    try:
        if check_cancelled:
            check_cancelled()

        resident = service_pipeline("chat")
        if resident is not None and resident is not llama:
            resident.unload()
        llama.load_base_model(
            str(prepared.model), vision=False, prepared=prepared, check_cancelled=check_cancelled
        )
        if check_cancelled:
            check_cancelled()
        parts = []
        choice = {"finish_reason": None}

        def collect(chunk):
            if check_cancelled:
                check_cancelled()
            for item in chunk.get("choices", []):
                text = item.get("delta", {}).get("content")
                if text:
                    parts.append(text)
                if item.get("finish_reason"):
                    choice["finish_reason"] = item["finish_reason"]

        parameters = {
            "stream": True,
            "_rf_task": "prompt_enhancement" if instruction is not None else "rewrite",
            "max_tokens": prepared.settings.get("llm_hp_max_tokens", 256),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        if write:
            # A model that thinks gets room for it, and as little of it as it can do with.
            parameters.update(_rf_task="writing", max_tokens=write, reasoning_effort="low")
        elif instruction is not None:
            from ruinedfooocus.features.prompting.prompt_enhancement import PROMPT_ADDITION_FORMAT

            parameters["response_format"] = PROMPT_ADDITION_FORMAT
        llama.llm.handle_chat_completions(parameters, collect)
        if check_cancelled:
            check_cancelled()
        choice["message"] = {"content": "".join(parts)}
        if write:
            if choice["finish_reason"] == "length":
                raise RuntimeError("Its answer became too long.")
            return choice["message"]["content"]
        if instruction is not None:
            from ruinedfooocus.features.prompting.prompt_enhancement import image_prompt_result

            return image_prompt_result(choice, prompt)
        return restore_tags(prompt, clean_rewrite(choice["message"]["content"]) or prompt)
    except (model_management.InterruptProcessingException, CancelledError):
        raise
    except Exception as error:
        print(f"LLAMA ERROR: {error}")
        if write:
            raise RuntimeError(str(error)) from error
        return prompt
    finally:
        llama.unload()


# Below this many weights the app acts on a clear request itself (remember, forget, look
# at the picture). A required tool call only keeps llama.cpp from ending the reply
# before it: LFM3 1.7B wrote its answer first, then rambled to the token limit. Larger
# models (gpt-oss, Gemma 4, Muse, Inkling, Qwen4) call their tools well.
SMALL_MODEL = 4_000_000_000


def _only_thought(result, tool_calls):
    """Whether the reply reached its limit before the answer began."""
    return (
        result["finish_reason"] == "length"
        and bool(result["reasoning"].strip())
        and not result["text"].strip()
        and not tool_calls.seen
    )


def _answer_now(request, thoughts, capability):
    """The same request once more, for the answer only: the end of the thoughts goes with it,
    and the model thinks as little as it can."""

    left_out = ("tools", "tool_choice", "parallel_tool_calls", "_rf_reasoning", "reasoning_effort")
    request = {key: value for key, value in request.items() if key not in left_out}
    messages = [dict(message) for message in request["messages"]]
    note = (
        "\n\n(You have already thought about this. Your last notes:\n"
        + thoughts.strip()[-1500:]
        + "\nNow write only the answer, in the language of my message.)"
    )
    last = messages[-1]
    if isinstance(last.get("content"), str):
        last["content"] += note
    else:
        last["content"] = [*(last.get("content") or []), {"type": "text", "text": note}]
    return {
        **request,
        "messages": messages,
        "chat_template_kwargs": least_thinking(capability),
    }


class _RunawayReply(Exception):
    """Raised inside the stream when a reply loops."""


# Memory tool calls in one turn before it must answer (each one runs the turn again).
MEMORY_STEPS = 4
# How the memory tool's lines that report a real change begin.
CHANGE_WORDS = ("Remembered:", "Forgot:", "Memory updated:")


class pipeline:
    pipeline_type = ["llama"]

    llm = None
    model_settings = None
    runtime_name = None
    runtime_label = None
    fallback_reason = ""
    vision_projector = None
    loaded_paths = ()
    runtime_snapshot = None
    load_state = None

    def runtime_status(self):
        """Passive copies; selection/navigation never probes or acquires a runtime."""

        return deepcopy({"load": self.load_state, "initialized": self.runtime_snapshot})

    @staticmethod
    def sees(model):
        """Whether the model can look at a picture now: its reader is on this PC."""
        from ruinedfooocus.app.state import path_manager

        return requested_vision(model, settings.default_settings, True) and bool(
            reader_file(path_manager, settings.default_settings, model)
        )

    def turn_vision(self, model, vision, values=None):
        """Whether a chat turn loads the projector. A turn without pictures keeps one
        already loaded for this model (Load with a projector chosen): dropping it
        restarts llama-server now and again for the next picture, 15-18 s each for
        a 30B model, for the ~1 GB of VRAM a projector takes."""
        if vision or self.llm is None or not self.vision_projector:
            return vision
        return self.model_settings == self.current_model_settings(model, vision=True, values=values)

    def use_request_settings(self, values):
        """Take over the settings that go with each request (sampling and thinking); the
        loaded model stays, unlike with those in current_model_settings."""
        if hasattr(self.llm, "use_request_settings"):
            self.llm.use_request_settings(values)

    def current_model_settings(self, model=None, *, vision=False, values=None):
        from ruinedfooocus.features.models.model_identity import file_signature

        values = settings.default_settings if values is None else values
        load_profile = chat_load_profile(getattr(self, "model_annotation", None), values)
        values = load_profile.settings
        signatures = []
        for path in self.loaded_paths:
            try:
                signatures.append(tuple(file_signature(path)))
            except OSError:
                signatures.append((str(path), "missing"))
        keys = (
            "llama_backend",
            "cpu_everywhere",
            "llama_server_args",
            "llama_moe_cache_cpu_share_enabled",
            "llama_moe_cache_cpu_share",
            "llm_n_ctx",
            "llm_n_predict",
            "llm_n_gpu_layers",
            "llm_flash_attn",
            "llm_kv_cache_type",
            "llm_batch_size",
            "llm_mmap",
            "llama_mmproj",
            "llm_use_model_defaults",
        )
        selected = model or values.get("llama_localfile") or default_model()
        profile_identity = load_profile.identity
        return (selected, bool(vision), tuple(signatures), profile_identity) + tuple(
            json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
            for value in (values.get(key) for key in keys)
        )

    def parse_gen_data(self, gen_data):
        return gen_data

    def image_tool_capability(self):
        """Current initialized transport only; never load, acquire or probe."""
        from ruinedfooocus.features.models.model_identity import files_unchanged

        capability = dict(getattr(self.llm, "image_tool_capability", None) or {})
        signatures = getattr(self, "_image_tool_signatures", ())
        if not self.llm or not signatures or not files_unchanged(signatures):
            capability.update(available=False, binding=None, vision=False)
        return capability

    def _report_context(self, gen_data, timings, tool_prompt="", tools=None):
        """The context meter for this turn: llama.cpp's prompt count in parts."""

        timings = timings or {}
        parts = dict(gen_data.get("context_parts") or {})
        parts["tools"] = (tool_prompt or "") + (json.dumps(tools) if tools else "")
        try:
            report = context_usage.usage(
                self.llm,
                int(timings.get("prompt_n") or 0) + int(timings.get("cache_n") or 0),
                timings.get("cache_n"),
                parts,
                reply=timings.get("predicted_n"),
            )
        except Exception as error:  # The meter never breaks a reply.
            print(f"[Chat] Context meter: {error}")
            return
        # Auto context leaves room for images only beside a chat this long (see _image_room).
        shared.state["_chat_tokens"] = report["prompt"] + report["reply"]
        worker.add_result(gen_data["task_id"], "context_usage", report)

    def _memory_step(self, gen_data, arguments):
        """Run one memory tool call, then continue the turn: the model may make more
        changes (several notes) or read a note, and then answers. After MEMORY_STEPS
        the tool is withdrawn, so the turn always ends in an answer."""

        scope = gen_data.get("memory_scope")
        context = context_usage.context_size(self.llm)
        self._digest_if_needed(arguments, scope, context, gen_data)
        request = self._user_message(gen_data)
        kind = (memories.change_request(request) or (None,))[0]
        shown, note = memories.apply(arguments, scope, context=context, request=request)
        empty = kind == "remember" and not shown and note is None
        if (
            (kind == "forget" and not any(word in shown for word in CHANGE_WORDS)) or empty
        ) and not gen_data.get("_memory_changes"):
            # The model's call named no note (LFM3, one time in three), or nothing to save
            # (Qwen3.5 4B, which then said that it had remembered it).
            shown = memories.change_from_request(request, scope) or shown
        steps = int(gen_data.get("_memory_steps", 0)) + 1
        system, parts = self._with_current_memories(gen_data, shown)
        searched = isinstance(note, str) and note.startswith("Memory search:")
        searches = int(gen_data.get("_memory_searches", 0)) + bool(searched)
        lines = [line.strip().strip("*") for line in shown.strip().split("\n\n") if line.strip()]
        changed = [line for line in lines if line.startswith(CHANGE_WORDS)]
        nothing = [line for line in lines if not line.startswith(CHANGE_WORDS)]
        if not changed and not kind:
            # A question ("what do you remember?") that the model answered with a
            # call: its "Already remembered" or "Nothing like that" lines are noise,
            # and gpt-oss read the latter as "no notes about you".
            nothing, shown = [], ""
        made = [*gen_data.get("_memory_changes", []), *changed]
        if made and nothing:
            # Its request is done and it tried again: no hint to pick another note.
            note = None
        if made:
            told = (
                "\n\nYour memory calls for the user's latest message are done: "
                f"{'; '.join(made)}. Now answer the user and mention this in a few words; call "
                "memory again only for something else the message asked."
            )
        elif nothing and not note:
            told = (
                f"\n\nThe memory tool made no change: {'; '.join(nothing)}. That is normal, not "
                "a failure (you can save and forget notes); tell the user in a few words."
            )
        else:
            told = ""
        follow = {
            **gen_data,
            "context_parts": parts,
            "_memory_steps": steps,
            "_memory_changes": made,
            # What is left is a short confirmation: Inkling thought 400 tokens about it.
            "reasoning_level": gen_data.get("reasoning_level") or ("low" if made else None),
            # A call that changed nothing and read nothing ends the tool's use: the model
            # searched four times after "Already remembered" before answering.
            # Nor does searching again: Muse searched four times (80 s) for a note already
            # forgotten. Before saving, a model may well search and find nothing.
            "_memory_searches": searches,
            "_memory_tool_off": steps >= (2 if kind == "forget" and not made else MEMORY_STEPS)
            or (not changed and note is None)
            or (
                searched
                and kind != "remember"
                and (searches > 1 or note.endswith(": nothing found."))
            ),
            "system": system + (f"\n\n{note}" if note else "") + told,
        }
        answer = self.process(follow)
        if not isinstance(answer, str):
            return self._with_lines(answer, shown if changed else "")
        # A step that changed nothing is not shown beside one that did ("Forgot: X"
        # then "Nothing like that is remembered" read as if it had failed).
        if not changed and (made or any(word in answer for word in CHANGE_WORDS)):
            return answer
        if made:
            # "Already remembered: Ivan" beside "Remembered: Ivan" read as a contradiction.
            shown = re.sub(r"\n\n\*Already remembered:[^\n]*\*", "", shown)
        return answer + shown

    @staticmethod
    def _user_message(gen_data):
        history = gen_data.get("history") or []
        last = next((m for m in reversed(history) if m.get("role") == "user"), {})
        content = last.get("content")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        return str(content or "")

    @staticmethod
    def _with_lines(answer, shown):
        """A reply followed by the app's memory lines; when the turn went on to an image
        job, they follow that job's own reply."""
        if isinstance(answer, str):
            return answer + shown

        if not shown or not isinstance(answer, ImageToolContinuation):
            return answer
        resume = answer.resume
        # A result that needs a fix comes back as another image job.
        return dataclasses.replace(
            answer, resume=lambda result: pipeline._with_lines(resume(result), shown)
        )

    def _with_current_memories(self, gen_data, shown):
        """(system prompt, context parts) with the notes as they are after a change;
        those just saved are marked, so the model does not say "already saved"."""

        scope = gen_data.get("memory_scope")
        parts = dict(gen_data.get("context_parts") or {})
        fresh = {row["id"] for row in memories.load(scope) if f": {row['text']}*" in shown}
        old = parts.get("memories", "")
        new = memories.prompt_block(
            scope, context=context_usage.context_size(self.llm), fresh=fresh
        )
        system = gen_data.get("system") or ""
        parts["memories"] = new
        if old and old in system:
            return system.replace(old, new), parts
        return f"{system}\n\n{new}".strip(), parts

    def _in_english(self, text):
        """``text`` translated, to look it up in English notes; "" when that fails."""
        try:
            reply = self.llm.handle_chat_completions(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Translate this question into English. Do not answer it, "
                            f'write only the translation.\n\n"{text}"',
                        }
                    ],
                    "max_tokens": 200,
                    "temperature": 0,
                    "chat_template_kwargs": least_thinking(
                        getattr(self.llm, "reasoning_capability", None)
                    ),
                    "stream": False,
                }
            )
            message = (reply.get("choices") or [{}])[0].get("message") or {}
            return context_usage.strip_thinking(message.get("content"))
        except RuntimeError as error:  # The reply matters more than the notes.
            print(f"[Chat] Memory: no translation for the lookup ({error})")
            return ""

    def _recall(self, chat, request, scope):
        """Put the passages of the notes that fit this message before it. Not into the system
        prompt: a change there makes llama.cpp read the whole conversation again."""
        if not chat or chat[-1].get("role") != "user":
            return
        context = context_usage.context_size(self.llm)
        notes = memories.recall(request, scope, context)
        if not notes and memories.needs_translation(request, scope):
            notes = memories.recall(self._in_english(request), scope, context, translated=True)
        if not notes:
            return
        before = (
            "From your memory notes, perhaps of use for the message below (answer from them only "
            f"what they say):\n{notes}\n\nThe message:\n"
        )
        content = chat[-1]["content"]
        if isinstance(content, str):
            chat[-1]["content"] = before + content
        else:
            chat[-1]["content"] = [{"type": "text", "text": before}, *content]

    def _small_model(self):

        weights = model_parameters(next(iter(self.loaded_paths or ()), None))
        return bool(weights) and weights < SMALL_MODEL

    @classmethod
    def _must_use_memory(cls, gen_data, tools):
        """The first step of a turn whose message asks to remember or forget must call
        the memory tool: small models otherwise say "saved" and change nothing."""

        return (
            not gen_data.get("_memory_steps")
            and any(tool["function"]["name"] == "memory" for tool in tools or [])
            and memories.change_request(cls._user_message(gen_data)) is not None
        )

    def _digest_if_needed(self, arguments, scope, context, gen_data):
        """Before a long note is read, its digest is made once with this model."""

        try:
            args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
        except (ValueError, TypeError):
            return
        if not isinstance(args, dict) or str(args.get("action") or "").lower() != "read":
            return
        row = memories.find(args.get("id"), scope)
        if row is None or not memories.needs_digest(row, context, scope):
            return
        kwargs = least_thinking(getattr(self.llm, "reasoning_capability", None))

        def summarize(piece, limit):
            worker.check_interrupt(gen_data)
            reply = self.llm.handle_chat_completions(
                {
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": "You condense notes faithfully."},
                        {
                            "role": "user",
                            "content": piece
                            + f"\n\n---\nCondense the text above to at most {limit} "
                            "characters. Keep facts, names, numbers, decisions and section "
                            "names. No preamble.",
                        },
                    ],
                    "max_tokens": max(64, limit // 3 + 32),
                    "temperature": 0.2,
                    "chat_template_kwargs": kwargs,
                }
            )
            text = ((reply.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

            return context_usage.strip_thinking(text)[: limit * 2]

        print(f"[Chat] Memory: making the digest of {row['id']} ({len(row['details'])} chars)")
        memories.make_digest(row, summarize, context, scope)

    def _compact(self, gen_data, history):
        """Summarize the conversation (the page replaces older messages with it);
        with memory on, lasting facts it names are saved as memories. The summary so far stays
        as it is and the new one goes below it, and a conversation too long to read at once
        (after a change to a smaller model) is read in parts: LFM3 1.7B kept 23 of 30 facts
        so, and 15 when it rewrote one summary every time."""
        context = context_usage.context_size(self.llm)
        remember, scope = bool(gen_data.get("memory_enabled")), gen_data.get("memory_scope")
        thinking = least_thinking(getattr(self.llm, "reasoning_capability", None))
        changed = 0

        def count(text):
            return context_usage.count_tokens(self.llm, text)

        def notes_request(text):
            return context_usage.memory_request(
                text,
                context,
                # The current index, so it updates or deletes rather than duplicates.
                memories.prompt_block(scope, context=context),
                consolidate=memories.over_budget(scope, context),
            )

        def ask(request):
            worker.check_interrupt(gen_data)
            reply = self.llm.handle_chat_completions(
                {**request, "chat_template_kwargs": thinking, "stream": False}
            )
            message = (reply.get("choices") or [{}])[0].get("message") or {}
            return context_usage.parse_compaction(message.get("content") or "")

        def summarize(text, remember):
            """The summaries of ``text``, one for each part that fits the context."""
            nonlocal changed
            # The longer of the two requests decides how much of the text fits.
            frames = [context_usage.compaction_request("", context)]
            if remember:
                frames.append(notes_request(""))
            room = min(context_usage.compaction_room(frame, context, count) for frame in frames)
            written = []
            for part in context_usage.compaction_parts(text, room, count):
                summary, _ = ask(context_usage.compaction_request(part, context))
                if not summary:
                    raise RuntimeError("The model wrote no summary; the chat was not compacted.")
                written.append(summary)
                if remember:
                    changed += memories.apply_compaction(ask(notes_request(part))[1], scope)
            return written

        earlier = (gen_data.get("context_parts") or {}).get("summary", "")
        new = summarize(context_usage.transcript(history), remember)
        summary = "\n\n".join([*([earlier] if earlier else []), *new])
        # Together they take no more room than one summary may.
        while count(summary) > context_usage.compaction_request("", context)["max_tokens"]:
            shorter = summarize(summary, False)
            joined = "\n\n".join(shorter)
            summary = joined if count(joined) < count(summary) else shorter[-1]
            if summary == shorter[-1]:
                break
        print(
            f"[Chat] Compacted {len(history)} messages into {len(summary)} characters, read in "
            f"{len(new)} part{'s' if len(new) > 1 else ''}; {changed} memory changes"
        )
        return summary

    def unload(self):
        if self.llm is not None:
            self.llm.close()
        self.llm = None
        self.runtime_name = None
        self.runtime_label = None
        self.fallback_reason = ""
        self.vision_projector = None
        self.loaded_paths = ()
        self.model_settings = None
        self.moe_cache_cpu_share = None
        self.runtime_snapshot = None
        self.load_state = None
        self._image_tool_signatures = ()
        leases = getattr(self, "_artifact_leases", None)
        try:
            search = sys.modules.get("ruinedfooocus.features.chat.embedding_index")
            if search is not None:
                search.forget()
        finally:
            if leases is not None:
                for lease in leases.values():
                    lease.close()
                self._artifact_leases = {}
        gc.collect()

    def _load_prepared_model(
        self, model=None, progress=None, *, vision=False, prepared=None, **load_options
    ):
        from contextlib import ExitStack
        from ruinedfooocus.core.preparation import preparation_service

        previous = self.llm
        previous_leases = getattr(self, "_artifact_leases", None) or {}
        leases = {}
        self._artifact_leases = {}
        check = load_options.get("check_cancelled")

        class LeaseCancellation:
            def is_set(self):
                check()
                return False

        cancelled = LeaseCancellation() if check is not None else None
        try:
            for artifact in prepared.artifacts:
                if check is not None:
                    check()
                key = str(artifact.destination)
                lease = previous_leases.get(key)
                if lease is None:
                    lease = ExitStack()
                    lease.enter_context(
                        preparation_service.artifact_lease(
                            artifact.destination, cancelled=cancelled
                        )
                    )
                leases[key] = lease
            self.load_base_model(
                model, progress, vision=vision, prepared=prepared, _leased=True, **load_options
            )
        except BaseException:
            if previous is not None and self.llm is previous:
                self._artifact_leases = previous_leases
                for key, lease in leases.items():
                    if key not in previous_leases:
                        lease.close()
            else:
                for lease in {**previous_leases, **leases}.values():
                    lease.close()
            raise
        for key, lease in previous_leases.items():
            if key not in leases:
                lease.close()
        self._artifact_leases = leases

    def load_base_model(
        self,
        model=None,
        progress=None,
        *,
        vision=False,
        prepared=None,
        _leased=False,
        load_id=None,
        runtime_progress=None,
        check_cancelled=None,
    ):
        if prepared is not None and not _leased:
            return self._load_prepared_model(
                model,
                progress,
                vision=vision,
                prepared=prepared,
                load_id=load_id,
                runtime_progress=runtime_progress,
                check_cancelled=check_cancelled,
            )
        from ruinedfooocus.backends.llama.runtime_events import RuntimeLoad

        previous = getattr(self, "_runtime_load", None)
        if previous is not None:
            previous.cancel()

        def publish(event):
            if self._runtime_load is load:
                self.load_state = load.snapshot()
                if runtime_progress is not None:
                    runtime_progress(event)

        load = RuntimeLoad(load_id, publish, check_cancelled)
        self._runtime_load = load
        try:
            load.check()
            self._initialize_model(
                model, progress, vision=vision, prepared=prepared, runtime_load=load
            )
            load.check()
            load.emit(phase="ready", result=self.runtime_snapshot)
        except (CancelledError, model_management.InterruptProcessingException):
            if self._runtime_load is load:
                self.unload()
            load.emit(phase="cancelled", message="Model loading was cancelled.")
            raise
        except Exception:
            load.emit(phase="failed", message="The selected model could not be initialized.")
            raise

    def left_the_card(self):
        """Whether Windows moved part of the loaded model to system memory and it can go
        back now (see backends.llama.slipped)."""
        if self.llm is None:
            return False
        from ruinedfooocus.backends.llama import slipped

        try:
            return slipped.check(self.llm, next(iter(self.loaded_paths or ()), ""))
        except Exception as error:  # Measuring never stops a reply.
            print(f"[Chat] Graphics memory was not measured: {error}")
            return False

    def _initialize_model(
        self, model=None, progress=None, *, vision=False, prepared=None, runtime_load
    ):
        from ruinedfooocus.features.models.model_capabilities import (
            architecture_eligibility,
            catalogue_artifact,
            configured_runtime,
            local_architecture,
            task_eligibility,
            verified_local_artifact,
        )

        load_settings = (
            prepared.settings if prepared is not None else deepcopy(settings.default_settings)
        )
        requested_settings = deepcopy(load_settings)
        localfile = model or load_settings.get("llama_localfile") or default_model()
        runtime = configured_runtime()
        if not Path(localfile).is_file():
            decision = task_eligibility(
                catalogue_artifact(localfile, path_manager.DOWNLOADABLE_FILES), runtime
            )
            if not decision.allowed:
                raise ValueError(decision.reason)
        if prepared is not None:
            if not prepared.present:
                raise ValueError("The prepared model or projector is missing. Download it first.")
            llm_path = prepared.model
        else:
            llm_path = resolve_model(localfile, progress=progress)
        decision = architecture_eligibility(local_architecture(llm_path), runtime)
        if not decision.allowed:
            raise ValueError(decision.reason)
        annotation = verified_local_artifact(llm_path, path_manager.DOWNLOADABLE_FILES)
        from ruinedfooocus.features.chat.sampling_sources import (
            cached_sampling_source,
            reviewed_source_artifact,
        )

        sampling_source = cached_sampling_source(llm_path)
        annotation = annotation or reviewed_source_artifact(llm_path, sampling_source)
        if annotation is not None and vision and annotation["companions"]["image"]:
            decision = task_eligibility(annotation, runtime, "image")
            if not decision.allowed:
                raise ValueError(decision.reason)
        projector = (
            prepared.projector
            if prepared is not None
            else (
                projector_path(load_settings, llm_path, progress=progress)
                if vision
                and (
                    annotation is not None
                    or projector_setting(load_settings, llm_path) not in ("Auto", "None")
                )
                else None
            )
        )
        from ruinedfooocus.features.chat.model_discovery import read_sidecar

        # A model downloaded with Discover was paired with its projector then (sidecar), and
        # one that is named for the model and as wide as it is belongs to it too.
        discovered_pair = projector is not None and Path(projector).name in (
            read_sidecar(llm_path).get("mmproj"),
            verified_projector(path_manager, Path(llm_path)),
        )
        if (
            projector
            and projector_setting(load_settings, llm_path) == "Auto"
            and not discovered_pair
        ):
            paired = verified_local_artifact(projector, path_manager.DOWNLOADABLE_FILES)
            if (
                paired is None
                or annotation is None
                or paired["id"] not in annotation["companions"]["image"]
            ):
                raise ValueError(
                    "The automatic projector does not match the verified model. Restore its matching projector or explicitly choose a custom pair."
                )
        from ruinedfooocus.features.models.model_identity import file_signature, files_unchanged

        load_profile = chat_load_profile(annotation, load_settings)
        load_settings = load_profile.settings
        source_signatures = [file_signature(path) for path in (llm_path, projector) if path]
        template_signatures = (
            [file_signature(load_profile.template_path)] if load_profile.template_path else []
        )
        runtime_load.check()
        from ruinedfooocus.app.resource_lifecycle import (
            release_audio_runtime,
            require_compute_owner,
        )

        # service_scope already reclaims inactive resident service weights under
        # shared admission. A direct caller cannot evict or load outside it.
        require_compute_owner()
        self.unload()
        # One heavy runtime at a time: audio.cpp keeps its model in VRAM after a job.
        release_audio_runtime()
        self.model_annotation = annotation
        self.vision_projector = projector
        if progress:
            progress(None, None, None)
        with TimeIt("Load LLM"):
            print(f"Loading {localfile}")
            from ruinedfooocus.app.arguments import args

            runtime_settings = load_settings.copy()
            runtime_settings["llama_mmproj"] = str(projector) if projector else "None"
            from ruinedfooocus.packaging.backend_preferences import effective_backends

            runtime_settings["llama_backend"] = effective_backends(load_settings)["llama"]
            # llama.cpp probes its own devices; a CPU PyTorch wheel does not
            # mean Vulkan is unavailable (notably in WSL setups).
            gpu = (
                not force_cpu_for_auxiliary(args)
                and runtime_settings.get("llama_backend", "Auto") != "CPU"
            )

            def native_progress(event):
                # Server readiness precedes profile/file validation below.
                if event["phase"] != "ready":
                    runtime_load.emit(event)

            client = NativeServer(
                llm_path,
                runtime_settings,
                gpu=gpu,
                model_defaults=load_profile.native_defaults,
                load_id=runtime_load.load_id,
                progress_callback=native_progress,
                check_cancelled=runtime_load.check,
            )
            try:
                runtime_load.check()
            except BaseException:
                client.close()
                raise
            self.llm = client
            self.runtime_label = client.runtime_label
            self.fallback_reason = client.fallback_reason
            self.moe_cache_cpu_share = client.moe_cache_cpu_share

        try:
            from ruinedfooocus.features.models.model_capabilities import RuntimeIdentity

            identity = client.runtime_snapshot["runtime_identity"]
            verified = identity.get("manifest_verified")
            initialized_runtime = RuntimeIdentity(
                "llama.cpp",
                identity.get("tag") if verified else None,
                origin="initialized executable manifest"
                if verified
                else "initialized custom/unverified executable",
            )
            self.llm = ProfiledChatClient(
                client,
                annotation,
                load_settings,
                close=client.close,
                # A model without a profile still brings its own template: it decides
                # whether this model can call tools.
                template=(
                    load_profile.template
                    if load_profile.template is not None
                    else embedded_reasoning_template(llm_path)
                ),
                initialized=True,
                sampling_source=sampling_source,
                resources=source_signatures + template_signatures,
                vision=bool(projector),
                initialized_runtime=initialized_runtime,
                parameters=model_parameters(llm_path),
            )
        except Exception:
            client.close()
            self.llm = None
            raise

        if not files_unchanged(source_signatures + template_signatures):
            self.unload()
            raise ValueError(
                "Model or projector changed while loading; retry when files are stable."
            )

        self.runtime_name = "llama.cpp"
        self._image_tool_signatures = tuple(source_signatures + template_signatures)
        self.loaded_paths = tuple(signature[0] for signature in source_signatures)
        self.model_settings = self.current_model_settings(
            model, vision=vision, values=load_settings
        )
        self._prepared_request = prepared
        from ruinedfooocus.features.chat.model_preparation import runtime_selection_key

        runtime_load.check()
        snapshot = deepcopy(client.runtime_snapshot)
        snapshot["selection_key"] = runtime_selection_key(
            llm_path, requested_settings, vision=vision, projector=projector
        )
        snapshot["model_identity"]["projector_signature"] = next(
            (
                signature
                for signature in source_signatures
                if projector and signature[0] == str(Path(projector).resolve())
            ),
            None,
        )
        if annotation is not None:
            snapshot["model_identity"]["artifact"] = {
                key: annotation["artifact"].get(key) for key in ("sha256", "bytes")
            }
            if not snapshot["model_identity"].get("quantization"):
                snapshot["model_identity"]["quantization"] = annotation.get("quantization", {}).get(
                    "label"
                )
        self.runtime_snapshot = snapshot

    def _review_tool_result(
        self,
        gen_data,
        chat,
        request,
        files,
        *,
        shown,
        original_model,
    ):
        """After an image tool, run the Chat model once more on the result: it sees the
        picture (its own vision), or the Vision model's account of it, and replies in
        a sentence or two. Nothing when it could not see either way, or when Chat's
        Review switch is off. The image model unloaded it, so it loads
        again first."""

        reviewer = gen_data.get("vision_model") if gen_data.get("vision_enabled") else None
        if not gen_data.get("review_results", True) or not files:
            return "", None

        def check():
            worker.check_interrupt(gen_data)

        try:
            # Plain user and assistant turns, no tool messages: every family's template
            # takes them (Gemma 3, Mistral and Ministral refuse a tool role here).
            messages = deepcopy(chat)
            prompt = str(request.arguments.get("prompt") or "").strip()
            messages.append(
                {
                    "role": "assistant",
                    "content": "I made the image"
                    + (f" with this prompt: {prompt}" if prompt else ".")
                    + f" ({', '.join(Path(f).name for f in files)})",
                }
            )
            note = (
                "The tool finished and the user now sees the image. Check it against the "
                "request. Answer in this form, without calling a tool: first line MATCH "
                "if it fits, otherwise FIX: followed by the complete improved image prompt "
                "on that one line; then one or two sentences for the user on why."
            )
            reply = {"text": ""}

            def stream(chunk):
                check()
                for choice in chunk.get("choices", []):
                    reply["text"] += (choice.get("delta") or {}).get("content") or ""
                if reply["text"]:
                    worker.add_result(
                        gen_data["task_id"],
                        "preview",
                        gen_data["history"]
                        + [{"role": "assistant", "content": shown + "\n\n" + reply["text"]}],
                    )

            with worker.chat_stage(gen_data):
                # The image handoff restored it with its projector for this review
                # (see _review_vision); load it only when that did not happen. Not
                # the turn's prepared request: a text-only turn prepared none.
                # Only a model that can see: Inkling was loaded "with vision", the
                # review skipped, then loaded again without it (3 loads per image).
                if (self.llm is None or not self.vision_projector) and self.sees(original_model):
                    self.load_base_model(
                        original_model,
                        vision=True,
                        load_id=f"chat-review-{request.call_id}",
                        check_cancelled=check,
                    )
                if self.vision_projector:
                    source = gen_data.get("_tool_source_path")
                    # The review only judges the result against the request: low
                    # detail (512 px) unless the user asked for high, so a
                    # before/after pair costs about 700 vision tokens, not 2,600.
                    detail = "high" if gen_data.get("image_detail") == "high" else "low"
                    if request.name == "edit_image" and source and Path(source).is_file():
                        # An edit is judged against its source: only what was asked may
                        # change. Seeing the result alone, a style-reference "edit" that
                        # dropped the mug and half-recoloured the duck passed as MATCH.
                        messages.append(
                            {
                                "role": "user",
                                "content": note + " The first picture is the image before "
                                "the edit, the second the result. Anything changed that was "
                                "not asked for, or an asked change only partly made, is a FIX.",
                            }
                        )
                        attach_image(messages, source, detail=detail)
                    else:
                        messages.append({"role": "user", "content": note})
                    attach_image(messages, files[0], detail=detail)
                elif not reviewer:
                    # It cannot see and no Vision model is set: nothing to review with.
                    print(
                        "[Chat] Review skipped: this model has no vision and no Vision model is set."
                    )
                    return "", None
                else:
                    # This model cannot see: the Vision model looks, then it is restored.
                    observation = self.inspect_image(
                        review_messages(
                            files[0], request_text(chat), request.arguments.get("prompt", "")
                        ),
                        reviewer,
                        original_model,
                        gen_data,
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": note
                            + "\nThe Vision model's account of the image (you do not see it):\n"
                            + str(observation)[:8000],
                        }
                    )
                check()
                # A short verdict: the model's own off switch (or lowest effort) and
                # a bounded length.

                self.llm.handle_chat_completions(
                    {
                        "stream": True,
                        "messages": messages,
                        "max_tokens": 400,
                        "chat_template_kwargs": least_thinking(
                            getattr(self.llm, "reasoning_capability", None)
                        ),
                    },
                    stream,
                )
        except (model_management.InterruptProcessingException, CancelledError):
            raise
        except Exception as error:
            # The image is made; a failed look at it must not lose it.
            print(f"[Chat] Review failed: {error}")
            return "", None
        return review_verdict(reply["text"])

    def _answer_from_observation(self, chat, observation, gen_data, without=""):
        """The chat model's own answer to the user's question about a picture, from
        what the vision model saw (the reply showed that raw text before); the
        observation stays available, folded."""

        note = (
            "What the vision model sees in the picture (you cannot see it yourself; "
            "answer the user's question from this, briefly):\n" + observation
        )
        messages = deepcopy(chat)
        if messages and messages[0].get("role") == "system":
            # Without the tool rules: LFM3 wrote another <tool_call> into its answer.
            system = str(messages[0].get("content") or "").replace(without or "\0", "")
            messages[0]["content"] = f"{system}\n\n{note}"
        else:
            messages.insert(0, {"role": "system", "content": note})
        folded = (
            "\n\n<details><summary>What the vision model saw</summary>\n\n"
            + observation
            + "\n\n</details>"
        )
        try:
            answer = context_usage.strip_thinking(
                self.complete_text(messages, lambda: worker.check_interrupt(gen_data))
            )
        except CancelledError:
            raise
        except Exception as error:  # The observation is still the answer.
            print(f"[Chat] Answer from the picture failed: {error}")
            return "\n\n**Vision model feedback:**\n\n" + observation
        return "\n\n" + answer + folded

    def complete_text(self, messages, check_cancelled=None):
        parts = []

        def collect(chunk):
            if check_cancelled:
                check_cancelled()
            for choice in chunk.get("choices", []):
                content = choice.get("delta", {}).get("content")
                if content:
                    parts.append(content)

        if check_cancelled:
            check_cancelled()
        self.llm.handle_chat_completions({"stream": True, "messages": messages}, collect)
        if check_cancelled:
            check_cancelled()
        text = "".join(parts).strip()
        if not text:
            raise RuntimeError("The model returned no review text.")
        return text

    def inspect_image(self, messages, reviewer, original, gen_data, restore=True):
        """What the vision model says about a picture; ``original`` is loaded back after,
        unless the caller loads it next (``restore=False``)."""
        original_vision = bool(self.vision_projector)
        runtime_failed = False

        def progress(received, total, speed):
            worker.add_result(gen_data["task_id"], "download", (received, total, speed))

        try:
            options = (
                {"prepared": gen_data["_review_preparation"]}
                if gen_data.get("_review_preparation")
                else {}
            )
            self.load_base_model(
                reviewer,
                progress=progress,
                vision=True,
                check_cancelled=lambda: worker.check_interrupt(gen_data),
                **options,
            )
            return self.complete_text(
                messages, check_cancelled=lambda: worker.check_interrupt(gen_data)
            )
        except RuntimeError:
            runtime_failed = True
            raise
        finally:
            item = gen_data.get("_job") or worker.current_job()
            cancelled = item is not None and item.cancelled.is_set()
            # The reviewer is a temporary helper, never the conversation owner.
            if cancelled or runtime_failed:
                self.unload()  # The next chat turn loads the model again.
            elif restore and (
                reviewer != original
                or self.llm is None
                or bool(self.vision_projector) != original_vision
            ):
                options = (
                    {"prepared": gen_data["_chat_preparation"]}
                    if gen_data.get("_chat_preparation")
                    else {}
                )
                self.load_base_model(
                    original,
                    progress=progress,
                    vision=original_vision,
                    check_cancelled=lambda: worker.check_interrupt(gen_data),
                    **options,
                )

    def process(self, gen_data):

        if gen_data.get("unload"):
            self.unload()
            return {"unloaded": True}

        if gen_data.get("drafter_bench"):
            # Find fastest: the GPU is Chat's alone while each option is measured.
            from ruinedfooocus.backends.llama import drafter_bench

            self.unload()
            state = drafter_bench.STATE

            def progress(done, total, label):
                state.update(done=done, total=total, current=label)

            try:
                outcome = drafter_bench.run(
                    gen_data["drafter_bench"],
                    dict(settings.default_settings),
                    check=lambda: worker.check_interrupt(gen_data),
                    progress=progress,
                )
                drafter_bench.save(settings, gen_data["drafter_bench"], outcome)
                state.update(result=outcome, error=None)
                return {"drafter_bench": outcome}
            except (CancelledError, model_management.InterruptProcessingException):
                raise  # Stopped: no fault to show.
            except Exception as error:
                state.update(error=f"{type(error).__name__}: {error}")
                raise
            finally:
                state.update(running=False, current=None)

        if gen_data.get("load_only") and gen_data.get("_selection_current") is not None:
            if not gen_data["_selection_current"]():
                return {"skipped": True}

        if not gen_data.get("load_only"):
            worker.add_result(
                gen_data["task_id"],
                "preview",
                gen_data["history"]
                + [{"role": "assistant", "content": context_usage.THINKING_MARK}],
            )

        vision_enabled = gen_data.get("vision_enabled", False)
        original_model = (
            gen_data.get("model")
            or settings.default_settings.get("llama_localfile")
            or default_model()
        )
        # The first picture attached to the message.
        reference = gen_data.get("image_reference")
        if reference is not None:
            from ruinedfooocus.features.image_processing.native_image_formats import MAX_PIXELS

            check_image_size(reference, MAX_PIXELS)
        prepared = gen_data.get("_chat_preparation")
        needs_vision = (
            prepared.vision
            if prepared is not None
            else requested_vision(
                original_model, settings.default_settings, reference is not None or vision_enabled
            )
        )
        needs_vision = self.turn_vision(
            gen_data.get("model"),
            needs_vision,
            prepared.settings if prepared is not None else None,
        )
        borrows_vision = bool(
            reference is not None and vision_enabled and gen_data.get("_review_preparation")
        )

        # The other attached pictures are looked at beside it.
        more_pictures = (
            gen_data.get("chat_image_paths", ())[1:]
            if reference is not None and vision_enabled
            else ()
        )

        def look(messages, **options):
            return self.inspect_image(
                review_messages(
                    reference,
                    request_text(messages),
                    "",
                    detail=gen_data.get("image_detail", "standard"),
                    more=more_pictures,
                ),
                gen_data["vision_model"],
                original_model,
                gen_data,
                **options,
            )

        # Memory steps run the same message again: the picture was looked at already.
        observation = gen_data.get("_observation")
        if borrows_vision and observation is None and self.llm is None and not needs_vision:
            # Nothing is loaded (a 3D job just ran): look first, then load the chat model
            # once instead of before and after.
            observation = look(gen_data["history"], restore=False)
        source_changed = False
        if gen_data.get("load_only") and prepared is not None:
            from ruinedfooocus.features.chat.sampling_sources import (
                cached_sampling_source,
                source_contract,
            )

            source_changed = source_contract(
                getattr(self.llm, "sampling_source", None)
            ) != source_contract(cached_sampling_source(prepared.model))
        if (
            self.llm is None
            or source_changed
            or self.model_settings
            != self.current_model_settings(
                gen_data.get("model"),
                vision=needs_vision,
                values=prepared.settings if prepared is not None else None,
            )
            or self.left_the_card()
        ):
            if self.llm is not None and isinstance(self.model_settings, tuple):
                wanted = self.current_model_settings(
                    gen_data.get("model"),
                    vision=needs_vision,
                    values=prepared.settings if prepared is not None else None,
                )
                changed = [
                    f"{old!r:.60} -> {new!r:.60}"
                    for old, new in zip(self.model_settings, wanted, strict=False)
                    if old != new
                ]
                print(f"[Chat] Reloading the chat model: {'; '.join(changed) or 'same settings'}")

            def download_progress(received, total, speed):
                worker.add_result(gen_data["task_id"], "download", (received, total, speed))

            try:
                options = {"prepared": prepared} if prepared is not None else {}

                def check_load():
                    worker.check_interrupt(gen_data)
                    current = gen_data.get("_selection_current")
                    if current is not None and not current():
                        raise CancelledError("A newer model selection replaced this load")

                def runtime_progress(event):
                    worker.add_result(gen_data["task_id"], "runtime_progress", event)

                self.load_base_model(
                    gen_data.get("model"),
                    progress=download_progress,
                    vision=needs_vision,
                    load_id=gen_data.get("_runtime_load_id") or gen_data.get("task_id"),
                    runtime_progress=runtime_progress,
                    check_cancelled=check_load,
                    **options,
                )
            except CancelledError:
                raise
            except Exception as error:
                return {
                    "error": str(error),
                    "runtime_snapshot": getattr(self, "runtime_snapshot", None),
                    "load_state": getattr(self, "load_state", None),
                    "active_model": str(self.loaded_paths[0])
                    if self.llm and self.loaded_paths
                    else None,
                }

        self.use_request_settings(
            prepared.settings if prepared is not None else settings.default_settings
        )
        if gen_data.get("load_only"):
            sampling_state = getattr(self.llm, "sampling_state", lambda: None)()
            runtime_state = {
                "runtime_name": self.runtime_name,
                "runtime_label": self.runtime_label,
                "fallback_reason": self.fallback_reason,
                "runtime_snapshot": getattr(self, "runtime_snapshot", None),
                "load_state": getattr(self, "load_state", None),
            }
            if getattr(self, "moe_cache_cpu_share", None) is not None:
                runtime_state["moe_cache_cpu_share"] = self.moe_cache_cpu_share
            return {
                "ready": True,
                **runtime_state,
                "reasoning_capability": getattr(self.llm, "reasoning_capability", None),
                "sampling_state": sampling_state,
                "active_model": str(self.loaded_paths[0])
                if self.loaded_paths
                else gen_data.get("model"),
            }

        system_prompt = gen_data["system"]

        h = gen_data["history"]
        if gen_data.get("compact"):
            return self._compact(gen_data, h)
        force_image = bool(gen_data.get("force_image", False))
        tool_context = gen_data.get("_image_tool_context")
        tool_capability = {}
        permissions = gen_data.get("_chat_tool_permissions")
        permitted_tools = permissions is not None and (
            permissions.enable_image_generation or permissions.update_create_prompt
        )
        if permitted_tools:
            tool_capability = self.image_tool_capability()
            if tool_context is None:
                from ruinedfooocus.app.api_runtime import capture_image_tool_context

                tool_context = capture_image_tool_context(gen_data, pipeline=self)

            tools = context_usage.lean_tools(
                image_tool_schemas(tool_context, tool_capability),
                context_usage.context_size(self.llm),
            )
        else:
            tools = None
        image_names = {t["function"]["name"] for t in tools or []}
        small = self._small_model()
        request = self._user_message(gen_data)
        action = (
            small_model_action(request) if small and not force_image and reference is None else None
        )
        if action == "process_image" and action not in image_names:
            action = None  # "Upscale this" without a picture: the model says what is missing.
        lacking = ""
        # Video, 3D and audio jobs: with the same permissions as image tools.
        if (
            gen_data.get("media_tools")
            and permissions is not None
            and permissions.enable_image_generation
            and self.image_tool_capability().get("available") is True
        ):
            chosen = gen_data["media_tools"]
            if action is not None:
                medium = media_tools.MEDIA_TOOLS.get(action)
                chosen = (
                    [medium]
                    if medium and (not isinstance(chosen, (list, tuple)) or medium in chosen)
                    else []
                )
            extra = media_tools.schemas(chosen if isinstance(chosen, (list, tuple)) else None)
            if extra:
                tools = [*(tools or []), *extra]
            if isinstance(chosen, (list, tuple)):
                lacking = media_tools.missing(chosen)
        if (
            gen_data.get("memory_enabled")
            and not gen_data.get("_memory_tool_off")
            and self.image_tool_capability().get("available") is True
        ):
            tools = [*(tools or []), memories.MEMORY_TOOL]
        if small and gen_data.get("_memory_steps") and not asks_for_media(request):
            # Answering after a memory change: LFM3 drew a picture after "forget".
            tools = None
        elif action is not None:
            tools = [t for t in tools or [] if t["function"]["name"] in (action, "memory")] or None
        offered = {t["function"]["name"] for t in tools or []}
        images = offered & image_names
        single_picture = small and "generate_image" in images and single_picture_request(request)
        if single_picture:
            for tool in tools:
                if tool["function"]["name"] == "generate_image":
                    tool["function"]["parameters"]["properties"].pop("count", None)
        tool_prompt = ""
        if images:
            tool_prompt = "\n" + image_tool_guidance(
                images, picture=getattr(tool_context, "source_id", None) is not None
            )
            tool_prompt += " Do not name the tool in replies." + _prompt_rule(tool_context)
        elif permitted_tools and not image_names:
            tool_prompt = (
                "\nThis chat model cannot make or edit pictures here. If asked for one, say so."
            )
        if offered.intersection(media_tools.MEDIA_TOOLS):
            tool_prompt += "\n" + (
                media_tools.GUIDANCE if "generate_audio" in offered else media_tools.MEDIA_GUIDANCE
            )
        if lacking:
            tool_prompt += "\n" + lacking
        if "memory" in offered:
            tool_prompt += "\n" + memories.MEMORY_GUIDANCE
        if permitted_tools:
            print("[Chat] Tools:", sorted(offered) or tool_capability.get("reason") or "off")
        if (
            gen_data.get("memory_enabled")
            and not gen_data.get("_memory_steps")
            and (small or not any(t["function"]["name"] == "memory" for t in tools or []))
        ):
            shown = memories.change_from_request(request, gen_data.get("memory_scope"))
            if shown:
                if small:
                    # LFM3 1.7B is trained to call its tool on such a message, and without one it
                    # wrote the call into 9 of 10 replies. The app's line says what was done; the
                    # model answers only what else the message says.
                    other = memories.beyond_request(request)
                    if not other:
                        return shown.strip()
                    system, parts = self._with_current_memories(gen_data, shown)
                    answer = self.process(
                        {
                            **gen_data,
                            "history": [*h[:-1], {**h[-1], "content": other}]
                            if isinstance(h[-1].get("content"), str)
                            else h,
                            "context_parts": parts,
                            "_memory_steps": MEMORY_STEPS,
                            "_memory_tool_off": True,
                            "system": system,
                        }
                    )
                    return self._with_lines(answer, shown)
                made = [line.strip().strip("*") for line in shown.strip().split("\n\n")]
                system, parts = self._with_current_memories(gen_data, shown)
                answer = self.process(
                    {
                        **gen_data,
                        "context_parts": parts,
                        "_memory_steps": MEMORY_STEPS,
                        "_memory_tool_off": True,
                        "_memory_changes": made,
                        "system": f"{system}\n\nThe app has just handled this message's memory "
                        f"request: {'; '.join(made)}. Tell the user in a few words.",
                    }
                )
                return self._with_lines(answer, shown)
        app_looks = (
            small
            and not force_image
            and reference is None
            and not gen_data.get("_memory_steps")
            and any(tool["function"]["name"] == "inspect_image" for tool in tools or [])
            and asks_about_picture(request)
        )
        forced_tool = (
            "edit_image"
            if reference is not None
            and any(tool["function"]["name"] == "edit_image" for tool in tools or [])
            else "generate_image"
        )
        if force_image and forced_tool in images:
            tool_prompt += "\nFor this turn the user explicitly selected an image action. Turn their current message into one appropriate image instruction."
        if reference is not None and "edit_image" in images:
            tool_prompt += (
                "\nThe user explicitly selected an image-to-image reference for this turn. "
                "Use their current message to edit it with the selected opaque source ID. The app owns the reference; do not invent a file path."
            )
        elif "generate_image" in images and not getattr(tool_context, "source_id", None):
            tool_prompt += "\nImage source: New image. Base the visual prompt on the current request without carrying over earlier image details."
        if vision_enabled:
            tool_prompt += (
                "\nReviewer observations are temporary reference data. "
                "Use them to answer the current request; they do not request generation. "
                "Do not claim direct visual access unless an image is attached."
            )
        chat = []
        if system_prompt or tool_prompt:
            chat.append({"role": "system", "content": system_prompt + tool_prompt})
        # Zero disables older history, but must still send the current message.
        configured_history = settings.default_settings.get("llm_chat_history")
        history_len = max(1, int(7 if configured_history is None else configured_history))
        if int(settings.default_settings.get("llm_chat_compact_at", 75) or 0) > 0:
            # The page compacts older messages into a summary before the context
            # fills: every message it sends is kept, none silently dropped.
            history_len = len(h)
        history_len = -min(history_len, len(h))
        # The window counts messages; start it on a user message so roles still
        # alternate after the system prompt, as many chat templates require.
        while history_len < -1 and h[history_len].get("role") != "user":
            history_len += 1

        def clean_content(text):
            return re.sub(r"!\[Image\]\([^)]*\)", "", text).strip()

        for idx in range(history_len, 0):
            c = json.loads(json.dumps(h[idx]))  # Thread safe Deep copy
            if tools and c.get("role") == "assistant":
                previous_action = image_tool_history(c.get("content"), f"call_image_{len(h) + idx}")
                if previous_action:
                    chat.extend(previous_action)
                    # The reply that came with the image stays part of the conversation,
                    # and a tool result is followed by the assistant, as templates expect.
                    said = re.sub(
                        r"<(think|thinking)>.*?(?:</\1>|$)",
                        "",
                        clean_content(c.get("content") or ""),
                        flags=re.S,
                    ).strip()
                    chat.append({"role": "assistant", "content": said or "Image generated."})
                    continue
            if c.get("role") == "assistant":
                if replayed := media_tools.replay(c.get("content"), f"call_media_{len(h) + idx}"):
                    said = replayed[-1]["content"]
                    replayed[-1]["content"] = (
                        re.sub(r"<(think|thinking)>.*?(?:</\1>|$)", "", said, flags=re.S).strip()
                        or "It is being made."
                    )
                    # Without tools in this turn a template may refuse tool messages.
                    chat.extend(replayed if tools else replayed[-1:])
                    continue
            if isinstance(c["content"], list) and all(
                item.get("type") == "text" for item in c["content"]
            ):
                c["content"] = "\n".join(item.get("text", "") for item in c["content"])
            if isinstance(c["content"], str):
                c["content"] = clean_content(c["content"])
                if c["role"] == "assistant":
                    # Thoughts are display-only, not conversation facts for the next turn.
                    c["content"] = re.sub(
                        r"<(think|thinking)>.*?(?:</\1>|$)", "", c["content"], flags=re.S
                    ).strip()
            else:
                try:
                    c["content"][0]["text"] = clean_content(c["content"][0]["text"])
                except Exception as e:
                    print(f"LLM: ({e}): {c}")
            chat.append(c)

        chat = transient_vision_messages(chat)
        if gen_data.get("memory_enabled") and memories.change_request(request) is None:
            self._recall(chat, request, gen_data.get("memory_scope"))

        if reference is not None and vision_enabled and self.vision_projector:
            for picture in (reference, *more_pictures):
                attach_image(chat, picture, detail=gen_data.get("image_detail", "standard"))
        elif borrows_vision:
            # This model cannot see. The Vision model chosen in Chat looks at the image
            # and its observations go to this turn; the Chat model is then restored.
            if observation is None:
                observation = look(chat)
            gen_data["_observation"] = observation
            attach_reviewer_observation(chat, observation)

        print("Thinking...")
        with TimeIt("LLM thinking"):
            result = {
                "text": "",
                "reasoning": "",
                "finish_reason": None,
            }
            tool_calls = ImageToolCallBuffer()

            def response_text():
                if result["reasoning"]:
                    return f"<think>{result['reasoning']}</think>\n\n{result['text']}"
                return result["text"]

            def callback(chunk):
                # Stop must end the reply on every kind of turn, not only one with files.
                worker.check_interrupt(gen_data)
                if isinstance(chunk.get("timings"), dict):
                    result["timings"] = chunk["timings"]
                if len(chunk.get("choices", [])) == 0:
                    return
                if len(chunk["choices"]) != 1 and any(
                    choice.get("delta", {}).get("tool_calls") for choice in chunk["choices"]
                ):
                    tool_calls.error = ImageToolValidationError(
                        "Only one image tool choice is allowed per turn."
                    )
                result["finish_reason"] = (
                    chunk["choices"][0].get("finish_reason") or result["finish_reason"]
                )
                try:
                    delta = chunk["choices"][0]["delta"]
                except (KeyError, IndexError, TypeError):
                    print(f"ERROR: No delta? {chunk}")
                    return

                result["reasoning"] += delta.get("reasoning_content") or ""
                result["text"] += delta.get("content") or ""
                if delta.get("content"):
                    cut = context_usage.loop_start(result["text"])
                    if cut is not None:
                        result["text"] = result["text"][:cut].rstrip()
                        raise _RunawayReply()
                elif delta.get("reasoning_content") and not result["text"]:
                    # Thoughts of a second request are looked at on their own.
                    if context_usage.only_repeats(result["reasoning"][thought_before:]):
                        raise _RunawayReply()
                if delta.get("reasoning_content") or delta.get("content"):
                    worker.add_result(
                        gen_data["task_id"],
                        "preview",
                        gen_data["history"] + [{"role": "assistant", "content": response_text()}],
                    )

                if "tool_calls" in delta:
                    tool_calls.add(delta["tool_calls"])

            reasoning_request = {}
            if gen_data.get("reasoning_level"):
                reasoning_request["reasoning_effort"] = gen_data["reasoning_level"]
            worker.add_result(
                gen_data["task_id"], "reasoning", self.llm.reasoning_state(reasoning_request)
            )
            chosen_sampling = gen_data.get("sampling") or {}
            if hasattr(self.llm, "sampling_state"):
                worker.add_result(
                    gen_data["task_id"],
                    "sampling",
                    self.llm.sampling_state({**reasoning_request, **chosen_sampling}),
                )
            request_body = {
                **reasoning_request,
                "stream": True,
                "messages": chat,
                **(
                    {
                        "tools": tools,
                        "tool_choice": (
                            {"type": "function", "function": {"name": forced_tool}}
                            if force_image and forced_tool in images
                            else {"type": "function", "function": {"name": "memory"}}
                            if not small and self._must_use_memory(gen_data, tools)
                            else "auto"
                        ),
                        "parallel_tool_calls": False,
                    }
                    if tools
                    else {}
                ),
            }
            if isinstance(gen_data.get("max_tokens"), int) and gen_data["max_tokens"] > 0:
                # Chat's Max tokens: without it a step ran to 3,147 tokens.
                request_body["max_tokens"] = gen_data["max_tokens"]
            request_body.update(chosen_sampling)
            if app_looks:
                arguments = {"source_id": tool_context.source_id, "question": request}
                call = {
                    "index": 0,
                    "id": "call_look",
                    "type": "function",
                    "function": {"name": "inspect_image", "arguments": json.dumps(arguments)},
                }
                callback(
                    {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
                )
            asked_again, thought_before = False, 0
            while not app_looks:
                try:
                    self.llm.handle_chat_completions(request_body, callback)
                    if (
                        not asked_again
                        and not small
                        and not tool_calls.seen
                        and request_body.get("tools")
                        and asks_for_media(self._user_message(gen_data))
                        and written_call(result["text"])
                    ):
                        print("[Chat] The model typed a tool call as text: asking for a real one.")
                        asked_again, result["finish_reason"], result["text"] = True, None, ""
                        thought_before = len(result["reasoning"])
                        request_body = {**request_body, "tool_choice": "required"}
                        continue
                    if asked_again or not _only_thought(result, tool_calls):
                        break
                    # gpt-oss thought about a phone's battery up to the limit, without a
                    # word of an answer.
                    print("[Chat] The model only thought: asking it for the answer.")
                    asked_again, result["finish_reason"] = True, None
                    thought_before = len(result["reasoning"])
                    request_body = _answer_now(
                        request_body,
                        result["reasoning"],
                        getattr(self.llm, "reasoning_capability", None),
                    )
                except _RunawayReply:
                    # The reply began repeating itself (an emoji loop to the token
                    # limit): it stops there, kept up to the loop.
                    print("[Chat] The reply started repeating itself: stopped it there.")
                    result["finish_reason"] = "stop"
                    if asked_again or result["text"].strip() or tool_calls.seen:
                        break
                    asked_again, result["finish_reason"] = True, None
                    thought_before = len(result["reasoning"])

                    # Its notes end where they began to repeat, or it would go on so.
                    thoughts = result["reasoning"]
                    request_body = _answer_now(
                        request_body,
                        thoughts[: context_usage.loop_start(thoughts)],
                        getattr(self.llm, "reasoning_capability", None),
                    )
                except RuntimeError as error:
                    # The second request keeps its note.
                    chat = request_body["messages"] = context_usage.shortened(
                        request_body["messages"], error
                    )
            if result["finish_reason"] == "length":
                result["text"] += (
                    "\n\n[Response reached the token limit. Increase n_predict or context size in Settings.]"
                )
            elif not result["text"].strip() and not tool_calls.seen:
                result["text"] = "[The model returned no answer. Try rephrasing your message.]"
            text = response_text()
            if not app_looks:
                self._report_context(gen_data, result.get("timings"), tool_prompt, tools)

            if tool_calls.seen:
                text = media_tools.without_markers(text)
            else:
                text = media_tools.answered(text)
            media_call = tool_calls.call["function"]["name"]
            media_after = None
            # A template can replay an old call, including after _answer_now withdrew
            # the tools. Only dispatch functions actually offered on this request.
            if (
                tool_calls.seen
                and not tool_calls.error
                and (not request_body.get("tools") or media_call not in offered)
            ):
                return text + "\n\nTool call rejected: this action was not available for this turn."
            if tool_calls.seen and not tool_calls.error and media_call == "memory":
                return self._memory_step(gen_data, tool_calls.call["function"]["arguments"])
            if tool_calls.seen and not tool_calls.error and tools:
                if media_call in media_tools.MEDIA_TOOLS and any(
                    tool["function"]["name"] == media_call for tool in tools
                ):
                    _print_tool_call(media_call, tool_calls.call["function"]["arguments"])
                    try:
                        # A newer turn or a revoked permission stops it here.
                        media_permissions = gen_data.get("_chat_tool_permissions")
                        if (
                            media_permissions is None
                            or not media_permissions.enable_image_generation
                        ):
                            raise media_tools.MediaToolError("Media tools are off for this turn.")
                        media_permissions.check()
                        job_id = media_tools.start(
                            media_call,
                            tool_calls.call["function"]["arguments"],
                            # Only this chat's picture: "a small dragon" was built from the
                            # newest picture on disk, a chair.
                            attached=gen_data.get("chat_image_paths")
                            or [
                                gen_data[key]
                                for key in ("_tool_source_path", "_chat_picture")
                                if gen_data.get(key)
                            ][:1],
                            owner=gen_data.get("_chat_owner"),
                            latest=False,
                        )
                        return text + "\n\n" + media_tools.marker(job_id)
                    except media_tools.NeedsPicture as needed:
                        if not needed.prompt or "generate_image" not in image_names:
                            return text + "\n\nCould not start the job: " + str(needed)
                        # "Make a 3D model of a small dragon", with no picture in this
                        # chat: draw the dragon, then build the model from it.
                        print("[Chat] The model needs a picture: drawing it first.")
                        media_after = (media_call, tool_calls.call["function"]["arguments"])
                        tool_calls = ImageToolCallBuffer()
                        tool_calls.add(
                            [
                                {
                                    "index": 0,
                                    "id": "call_picture",
                                    "type": "function",
                                    "function": {
                                        "name": "generate_image",
                                        "arguments": json.dumps({"prompt": needed.prompt}),
                                    },
                                }
                            ]
                        )
                        result["finish_reason"] = "tool_calls"
                    except Exception as error:
                        return text + "\n\nCould not start the job: " + str(error)
            if tool_calls.seen or tool_calls.error:
                try:
                    if not tools:
                        raise ImageToolValidationError("Image tools are unavailable for this turn.")
                    if tool_capability.get("binding") != self.image_tool_capability().get(
                        "binding"
                    ):
                        raise ImageToolValidationError(
                            "The initialized Chat model or template changed."
                        )
                    request = tool_calls.finish(
                        tool_context,
                        tool_capability,
                        result["finish_reason"],
                        single_picture=single_picture,
                    )
                    _print_tool_call(request.name, request.arguments)
                    worker.check_interrupt(gen_data)
                    if request.name == "propose_create_prompt":
                        terminal = prompt_tool_result(request)
                        worker.add_result(gen_data["task_id"], "chat_prompt_proposal", terminal)
                        return text + "\n\nCreate prompt proposal is ready."

                    def make_resume(request, text, round_index, variation=0):
                        resumed = False

                        def resume(service_result):
                            nonlocal resumed
                            if resumed:
                                raise RuntimeError(
                                    "This image tool turn already has a terminal result."
                                )
                            resumed = True
                            if service_result.get("call_id", request.call_id) != request.call_id:
                                raise RuntimeError(
                                    "The image service returned a mismatched call ID."
                                )
                            status = service_result.get("status")
                            if status == "preview":
                                return (
                                    text
                                    + "\n\nImage action preview is ready. Use Run in the app to execute it."
                                )
                            if status in ("error", "cancelled"):
                                message = service_result.get("error", {}).get(
                                    "message", "Image action did not complete."
                                )
                                return text + "\n\nImage action " + status + ": " + message
                            if status != "completed":
                                raise RuntimeError("The image service returned no terminal result.")

                            check_tool_permissions(request)
                            if request.name == "inspect_image":
                                observation = service_result.get("text")
                                if not isinstance(observation, str) or not observation.strip():
                                    raise RuntimeError(
                                        "The vision reviewer returned no observation."
                                    )
                                # Only the answer from the look: the text before the call
                                # was a guess or "I'll inspect the image" (LFM3, Muse).
                                return self._answer_from_observation(
                                    chat, observation, gen_data, without=tool_prompt
                                ).lstrip()

                            files = service_result.get("images")
                            if not isinstance(files, (tuple, list)) or not files:
                                raise RuntimeError("The image action produced no completed image.")
                            prompt = request.arguments.get("prompt", "")
                            if request.name == "generate_image":
                                # The caption shows the prompt each picture was made from.
                                prompt = single_image_prompt(prompt, image_tool_count(request))
                            answer = text
                            from ruinedfooocus.integrations.media_paths import media_file_url

                            for file in files:
                                url = media_file_url(file)
                                # Later turns tell the model about it.
                                remember_image(url, file, prompt)
                                # An upscale or background removal has no prompt.
                                caption = f"\n*{prompt}*\n" if prompt.strip() else "\n"
                                answer += f"{caption}\n![Image]({url})\n"
                            # The Chat model looks at what it made and says whether it fits;
                            # with rounds left, its improved prompt runs again (Review rounds).
                            # An upscale or background removal keeps the picture's
                            # content: reviewing it needs the chat model's vision
                            # back (an 18 s reload for Qwen4) and finds nothing.
                            reviewed_data = (
                                gen_data
                                if request.name != "process_image"
                                else {**gen_data, "review_results": False}
                            )
                            review, improved = self._review_tool_result(
                                reviewed_data,
                                chat,
                                request,
                                files,
                                shown=answer,
                                original_model=original_model,
                            )
                            answer += review
                            rounds = int(settings.default_settings.get("llm_review_rounds", 2))
                            if improved and round_index < rounds:
                                arguments = {**request.arguments, "prompt": improved}
                                context = request.context
                                source = gen_data.get("_tool_source_path")
                                if request.source_id is not None and source:
                                    # The first edit became the Editor session's current
                                    # image: the retry edits the original again, in a
                                    # fresh session (the old revision was refused).
                                    from ruinedfooocus.server.routes.chat import (
                                        _editor_context,
                                    )

                                    fresh = _editor_context(Path(source), request.owner)
                                    context = dataclasses.replace(
                                        context,
                                        session_id=fresh["session_id"],
                                        revision=fresh["revision"],
                                        source_id=fresh["source_id"],
                                    )
                                    arguments["source_id"] = fresh["source_id"]
                                again = dataclasses.replace(
                                    request,
                                    call_id=f"{request.call_id}-r{round_index + 1}",
                                    arguments=arguments,
                                    context=context,
                                    # The chat model reloaded around the image job: the
                                    # next call belongs to the model loaded now (the old
                                    # binding failed every retry as "model changed").
                                    runtime_binding=self.image_tool_capability().get("binding"),
                                )
                                shown = (
                                    answer + "\n\n" + f"Trying again ({round_index + 1}/{rounds})."
                                )
                                worker.add_result(
                                    gen_data["task_id"],
                                    "preview",
                                    gen_data["history"] + [{"role": "assistant", "content": shown}],
                                )
                                return ImageToolContinuation(
                                    again,
                                    self,
                                    make_resume(again, shown + "\n", round_index + 1, variation),
                                    original_model,
                                    bool(self.vision_projector),
                                )
                            return answer

                        return resume

                    def then_media(resume):
                        """The job that was waiting for this picture starts after it."""
                        if media_after is None:
                            return resume

                        def run(service_result):
                            answer = resume(service_result)
                            if isinstance(answer, ImageToolContinuation):  # Another try.
                                return dataclasses.replace(answer, resume=then_media(answer.resume))
                            files = service_result.get("images")
                            if service_result.get("status") != "completed" or not files:
                                return answer
                            try:
                                job_id = media_tools.start(
                                    *media_after,
                                    attached=[str(files[0])],
                                    owner=gen_data.get("_chat_owner"),
                                    latest=False,
                                )
                            except Exception as error:
                                return f"{answer}\n\nCould not start the job: {error}"
                            return f"{answer}\n\n{media_tools.marker(job_id)}"

                        return run

                    # The image handoff restores the model afterwards: with its
                    # projector when a review follows, so the review need not load
                    # it a second time.
                    if (
                        gen_data.get("review_results", True)
                        and request.name != "process_image"
                        # A model that cannot see skips the review: coming back "with
                        # vision" only loaded it twice (Inkling: 7 loads in 8 turns).
                        and self.sees(original_model)
                    ):
                        # The review loads the model with vision (the projector picked
                        # in Chat, or its paired one) when it has none: come back with
                        # it now instead. A name check missed Qwen4's split files and
                        # the model loaded twice (19 s each).
                        gen_data["_review_vision"] = True
                    return ImageToolContinuation(
                        request,
                        self,
                        then_media(make_resume(request, text, 0)),
                        original_model,
                        bool(self.vision_projector),
                    )
                except ImageToolValidationError as error:
                    _print_tool_call(
                        f"{tool_calls.call.get('function', {}).get('name')} (rejected: {error})",
                        tool_calls.call.get("function", {}).get("arguments"),
                    )
                    terminal = image_tool_error(
                        tool_calls.call.get("id"),
                        tool_calls.call.get("function", {}).get("name"),
                        error,
                    )
                    worker.add_result(gen_data["task_id"], "image_tool_result", terminal)
                    text += "\n\nImage action rejected: " + str(error)

        return text


def review_verdict(reply):
    """(text for the user, improved prompt or None) from a review that answers
    "MATCH" or "FIX: <improved prompt>" on its first line, then a reason. A reply in
    another form is shown as it is and starts no new round."""
    text = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S).strip()
    if not text:
        return "", None
    first, _, rest = text.partition("\n")
    first, rest = first.strip().strip("*").strip(), rest.strip()
    upper = first.upper()
    if upper.startswith("MATCH"):
        return "\n\n**Review:** matches the request." + (f" {rest}" if rest else ""), None
    if upper.startswith("FIX"):
        improved = first[3:].lstrip(" :").strip().strip('"')
        if len(improved) >= 8:
            reason = f" {rest}" if rest else ""
            return (
                f"\n\n**Review:** needs a fix.{reason}\n\n*Improved prompt:* {improved}",
                improved,
            )
    return "\n\n" + text, None


def _print_tool_call(name, arguments):
    """What the chat model asked for, in the console: never the prompt (private)."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = {}
    shown = {
        key: value
        for key, value in (arguments.items() if isinstance(arguments, Mapping) else ())
        if key in ("model", "count", "operation", "language", "picture", "speakers")
    }
    print(f"[Chat] Tool call: {name} {json.dumps(shown, ensure_ascii=False)}")


def _prompt_rule(tool_context):
    """One line on how to write the image prompt for the model Create has selected."""
    try:
        from ruinedfooocus.features.prompting.one_button.prompt_formats import writing_rule

        settings = getattr(tool_context, "settings", None) or {}
        rule = writing_rule(settings.get("base_model_name"))
    except Exception:
        return ""
    return " " + rule if rule else ""
