"""What a Chat turn sends to the model: every picture, the sampling the user chose, and a
long chat shortened by whole exchanges."""

from contextlib import ExitStack
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from ruinedfooocus.features.chat.context_usage import without_oldest_exchange
from ruinedfooocus.server.routes import chat
from ruinedfooocus.server.schemas import ChatCompletionRequest
from tests.test_comfy_template_route import stand_in_module

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = "ruinedfooocus.features.chat.llama_pipeline"


def pipeline_module():
    if PIPELINE in sys.modules:
        return sys.modules[PIPELINE]
    worker, comfy = ModuleType("async_worker"), ModuleType("comfy")
    comfy.model_management = ModuleType("comfy.model_management")
    with ExitStack() as stack:
        for name, module in (
            ("ruinedfooocus.app.async_worker", worker),
            ("comfy", comfy),
            ("comfy.model_management", comfy.model_management),
        ):
            stack.enter_context(stand_in_module(name, module))
        from ruinedfooocus.features.chat import llama_pipeline
    sys.modules.pop(PIPELINE, None)  # Imported against stand-ins: not kept for others.
    return llama_pipeline


class Model:
    """Answers when the chat has at most ``room`` messages."""

    reasoning_capability = image_tool_capability = None

    def __init__(self, room=99):
        self.room, self.asked = room, []

    def reasoning_state(self, data):
        return {}

    def handle_chat_completions(self, body, callback):
        self.asked.append({**body, "messages": list(body["messages"])})
        if len(body["messages"]) > self.room:
            raise RuntimeError("llama-server: 400: exceed_context_size_error")
        callback({"choices": [{"index": 0, "delta": {"content": "Yes."}, "finish_reason": "stop"}]})


class TurnTests(unittest.TestCase):
    def setUp(self):
        self.module = pipeline_module()
        worker = SimpleNamespace(
            add_result=lambda *event: None, check_interrupt=lambda gen_data: None
        )
        kind = self.module.pipeline
        for item in (
            patch.object(self.module, "worker", worker),
            patch.object(kind, "current_model_settings", lambda *a, **k: "same"),
            patch.object(kind, "left_the_card", lambda self: False),
            patch.object(kind, "turn_vision", lambda self, model, vision, values=None: vision),
            patch.object(kind, "_report_context", lambda *a, **k: None),
        ):
            item.start()
            self.addCleanup(item.stop)

    def turn(self, model, history, **data):
        pipeline = self.module.pipeline()
        pipeline.llm, pipeline.model_settings = model, "same"
        pipeline.vision_projector = data.pop("projector", None)
        return pipeline.process(
            {"task_id": 1, "model": "m.gguf", "system": "Be brief.", "history": history, **data}
        )

    def tool_turn(
        self, text, *, small=True, memory=False, model=None, source="img_example", **kwargs
    ):
        from ruinedfooocus.features.chat import image_tool_requests as image
        from tests.test_chat_media_tools import _installed

        model = model or Model()
        policy = image.ChatPermissionSession().capture(("test",), enable_image_generation=True)
        context = image.ImageToolContext(
            policy.owner,
            "run",
            {},
            permissions=policy,
            session_id="session1" if source else None,
            source_id=source,
            revision=1 if source else None,
            edit_operations=("edit",),
            process_operations=("upscale", "remove_background"),
        )
        with (
            patch.object(self.module.pipeline, "_small_model", return_value=small),
            patch.object(
                self.module.pipeline,
                "image_tool_capability",
                return_value={"available": True, "binding": "test"},
            ),
            patch.object(image, "generation_models", return_value=[]),
            patch.object(image, "edit_models", return_value=[]),
            patch.object(self.module.media_tools, "installed", side_effect=_installed),
        ):
            reply = self.turn(
                model,
                [{"role": "user", "content": text}],
                _image_tool_context=context,
                _chat_tool_permissions=policy,
                media_tools=["video", "audio"],
                memory_enabled=memory,
                **kwargs,
            )
        return model.asked[-1], reply

    def test_small_turn_uses_only_live_tools_and_their_instructions(self):
        for text, expected in (
            ("Make a video of a canyon", ["generate_video"]),
            ("Збільш роздільну здатність", ["process_image"]),
            ("Translate to Polish: a picture", []),
            ("Create a song about snow", []),
        ):
            with self.subTest(text=text):
                body, _ = self.tool_turn(text)
                self.assertEqual([t["function"]["name"] for t in body.get("tools", [])], expected)
                system = body["messages"][0]["content"]
                self.assertNotIn("Image source: New image", system)
                self.assertNotIn("edit_image", system)
                if text.startswith("Create a song"):
                    self.assertIn("No installed model can make audio", system)
                else:
                    self.assertNotIn("No installed model", system)
                if not expected:
                    self.assertNotIn("tool_choice", body)
                elif "generate_video" in expected:
                    self.assertNotIn("speech", system)
                    props = body["tools"][0]["function"]["parameters"]["properties"]
                    self.assertEqual(props["model"]["enum"], ["wan.safetensors"])
                else:
                    self.assertNotIn("Media tools:", system)
                    self.assertIn("process_image", system)

    def test_large_and_ambiguous_turns_keep_the_full_offer(self):
        for small, text in (
            (False, "Make a video"),
            (True, "Create a video poster"),
            (True, "Make a video and also draw an image"),
        ):
            body, _ = self.tool_turn(text, small=small)
            self.assertEqual(
                {t["function"]["name"] for t in body["tools"]},
                {"generate_image", "edit_image", "process_image", "generate_video"},
            )
            self.assertEqual(body["tool_choice"], "auto")

    def test_a_picture_named_after_another_medium_stays_a_picture(self):
        from ruinedfooocus.features.chat.chat_tools import small_model_action

        for text in (
            "Make a video game character with a sword",
            "Make an animation style picture of a cat",
            "Create a music box in a snowy window",
            "Generate a podcast studio interior",
            "Produce a clip-on tie, product photo",
            "Upscale this video",
        ):
            self.assertIsNone(small_model_action(text), text)
        for text, action in (
            ("Create a video of waves", "generate_video"),
            ("make a video", "generate_video"),
            ("Создай видео с волнами", "generate_video"),
            ("Animate this picture", "generate_video"),
            ("Create music for a quiet morning", "generate_audio"),
            ("Read it aloud", "generate_audio"),
            ("Upscale this", "process_image"),
            ("Hi.", "text"),
        ):
            self.assertEqual(small_model_action(text), action, text)

    def test_a_typed_tool_call_is_asked_for_again(self):
        from ruinedfooocus.features.chat.chat_tools import written_call

        class Types(Model):
            def handle_chat_completions(self, body, callback):
                self.asked.append(body)
                delta = {"content": '{"action": "dalle.text2im", "action_input": "{}"}'}
                if body["tool_choice"] == "required":
                    call = {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "generate_image", "arguments": '{"prompt":"a fox"}'},
                    }
                    delta = {"tool_calls": [call]}
                callback({"choices": [{"delta": delta, "finish_reason": "stop"}]})

        model = Types()
        _, continuation = self.tool_turn(
            "Draw a fox", small=False, model=model, review_results=False
        )
        self.assertEqual([body["tool_choice"] for body in model.asked], ["auto", "required"])
        self.assertEqual(continuation.request.name, "generate_image")
        self.assertTrue(written_call('<audio src="https://example.test/a.mp3" /> (Note: ...)'))
        self.assertFalse(written_call('{"title": "A fox"}'))
        self.assertFalse(written_call("Use <audio src=...> in HTML."))
        # An answer that only contains JSON, or was asked for as JSON, stays an answer.
        for small, text in ((False, "Give me an example of an agent call"), (True, "Draw a fox")):
            model = Types()
            self.tool_turn(text, small=small, model=model)
            self.assertEqual(len(model.asked), 1)

    def test_a_request_is_understood_in_every_language(self):
        from ruinedfooocus.features.chat.image_tool_requests import (
            asks_about_picture,
            asks_for_media,
        )

        for text in (
            "Entferne den Hintergrund",
            "Lies das vor",
            "Crée une vidéo de vagues",
            "Enlève l'arrière-plan",
            "Haz un vídeo de olas",
            "Rimuovi lo sfondo",
            "Remova o fundo",
            "Lees het voor",
            "Zrób piosenkę",
            "Ta bort bakgrunden",
            "Arka planı kaldır",
            "背景を消して",
            "배경을 지워 줘",
            "做一个海浪的视频",
        ):
            self.assertTrue(asks_for_media(text), text)
        for text in (
            "Quelle est la capitale de la France ?",
            "Wie spät ist es?",
            "Explícame la fotosíntesis",
            "Écris un poème sur la mer",
            "日本の首都はどこですか",
            "中国的首都是哪里?",
        ):
            self.assertFalse(asks_for_media(text), text)
        # Still a question about the picture, not a wish to change it.
        self.assertTrue(asks_about_picture("Was ist im Hintergrund des Bildes?"))

    def test_a_utility_without_a_picture_keeps_the_other_tools(self):
        body, _ = self.tool_turn("Upscale this", source=None)
        self.assertIn("generate_image", [t["function"]["name"] for t in body["tools"]])

    def test_memory_only_and_forced_image_turns(self):
        body, _ = self.tool_turn("Hi", memory=True)
        self.assertEqual([t["function"]["name"] for t in body["tools"]], ["memory"])
        self.assertNotIn("Image tools:", body["messages"][0]["content"])
        self.assertNotIn("Media tools:", body["messages"][0]["content"])
        body, _ = self.tool_turn("Make a video", force_image=True)
        self.assertEqual(body["tool_choice"]["function"]["name"], "generate_image")

    def test_two_subjects_do_not_queue_two_jobs(self):
        class CountsSubjects(Model):
            def handle_chat_completions(self, body, callback):
                self.asked.append(body)
                call = {
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "generate_image",
                        "arguments": '{"prompt":"two boats","count":"2"}',
                    },
                }
                callback(
                    {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
                )

        for text, expected in (
            ("Make a picture of two boats", False),
            ("Make two pictures of boats", True),
            ("Make a picture of two boats in two variations", True),
        ):
            body, continuation = self.tool_turn(text, model=CountsSubjects(), review_results=False)
            properties = body["tools"][0]["function"]["parameters"]["properties"]
            self.assertEqual("count" in properties, expected)
            self.assertEqual("count" in continuation.request.arguments, expected)

    def test_never_execute_an_unoffered_memory_call_even_on_retry(self):
        class Replay(Model):
            def handle_chat_completions(self, body, callback):
                self.asked.append(body)
                if len(self.asked) == 1 and "tools" in body:
                    callback(
                        {
                            "choices": [
                                {
                                    "delta": {"reasoning_content": "thinking"},
                                    "finish_reason": "length",
                                }
                            ]
                        }
                    )
                    return
                call = {
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "memory", "arguments": '{"action":"read"}'},
                }
                callback(
                    {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
                )

        for memory in (False, True):
            with patch.object(self.module.pipeline, "_memory_step") as apply:
                body, reply = self.tool_turn("Hi", memory=memory, model=Replay())
                self.assertNotIn("tools", body)
                apply.assert_not_called()
                self.assertIn("rejected", reply)

    @staticmethod
    def long_chat(exchanges):
        found = []
        for number in range(exchanges):
            found += [
                {"role": "user", "content": f"q{number}"},
                {"role": "assistant", "content": f"a{number}"},
            ]
        return [*found, {"role": "user", "content": "last"}]

    def test_a_long_chat_is_shortened_until_it_fits(self):
        model = Model(room=4)
        self.assertEqual(self.turn(model, self.long_chat(12)), "Yes.")
        sent = [message["content"] for message in model.asked[-1]["messages"]]
        self.assertEqual(sent[1:], ["q11", "a11", "last"])

    def test_a_last_message_that_does_not_fit_says_so(self):
        with self.assertRaisesRegex(ValueError, "The context is full"):
            self.turn(Model(room=0), self.long_chat(2))

    def test_a_chat_without_tools_is_shortened_the_same_way(self):
        from threading import Event

        from ruinedfooocus.app.api_runtime import chat_completion

        rows = [{"role": r, "content": str(n)} for n, r in enumerate(["user", "assistant"] * 3)]
        rows.append({"role": "user", "content": "last"})
        job = SimpleNamespace(cancelled=Event())
        model = Model(room=3)
        chat_completion(model, {"messages": rows}, job, "m")
        self.assertEqual([len(sent["messages"]) for sent in model.asked], [7, 5, 3])
        with self.assertRaisesRegex(ValueError, "The context is full"):
            chat_completion(Model(room=0), {"messages": rows}, job, "m")

    def test_a_tool_call_goes_with_its_result(self):
        rows = ["system", "user", "assistant", "tool", "assistant", "user", "assistant", "user"]
        chat_rows = [{"role": role, "n": n} for n, role in enumerate(rows)]
        shorter = without_oldest_exchange(chat_rows)
        self.assertEqual([row["n"] for row in shorter], [0, 5, 6, 7])
        shorter = without_oldest_exchange(shorter)
        self.assertEqual([row["n"] for row in shorter], [0, 7])
        self.assertIsNone(without_oldest_exchange(shorter))

    def test_chosen_sampling_reaches_the_model(self):
        model = Model()
        self.turn(model, self.long_chat(0), sampling={"temperature": 0.1, "top_k": 5})
        self.assertEqual((model.asked[0]["temperature"], model.asked[0]["top_k"]), (0.1, 5))
        self.turn(model, self.long_chat(0))
        self.assertNotIn("temperature", model.asked[1])

    def test_every_attached_picture_is_sent(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for number in range(3):
                paths.append(str(Path(folder) / f"{number}.png"))
                Image.new("RGB", (8 + number, 8)).save(paths[-1])
            data = {
                "image_source": "Uploaded image",
                "image_reference": Image.new("RGB", (8, 8)),
                "chat_image_paths": paths,
                "vision_enabled": True,
            }
            model = Model()
            with patch.object(self.module, "requested_vision", return_value=True):
                self.turn(model, self.long_chat(0), projector="eye.gguf", **data)
        parts = model.asked[0]["messages"][-1]["content"]
        kinds = [part["type"] for part in parts]
        self.assertEqual(kinds, ["text", "image_url", "image_url", "image_url"])

    def test_a_memory_line_follows_a_picture_that_is_made_again(self):
        """A review that asks for a fix returns another image job, not text."""
        job = self.module.ImageToolContinuation
        again = job(None, None, lambda result: f"Second {result}.", "m", False)
        first = job(None, None, lambda result: again, "m", False)
        shown = self.module.pipeline._with_lines(first, " *Remembered: tea*")
        self.assertEqual(shown.resume("bad").resume("try"), "Second try. *Remembered: tea*")

    def test_a_tool_call_that_is_no_object_is_only_named(self):
        self.module._print_tool_call("generate_video", "[1, 2]")

    def test_a_vision_model_asked_for_help_sees_every_picture(self):
        from ruinedfooocus.features.chat.llama_vision import review_messages

        pictures = [Image.new("RGB", (8, 8)) for _ in range(3)]
        found = review_messages(pictures[0], "compare", "", more=pictures[1:])
        self.assertEqual(sum(p["type"] == "image_url" for p in found[1]["content"]), 3)


class SettingsWithoutReloadTests(unittest.TestCase):
    def test_sampling_and_thinking_need_no_new_load(self):
        pipeline = pipeline_module().pipeline()
        key = pipeline.current_model_settings("m.gguf", values={"llm_n_gpu_layers": -1})
        changed = {
            "llm_n_gpu_layers": -1,
            "llm_sampling": {"temperature": 0.2},
            "llm_chat_reasoning_mode": "Off",
            "llm_rewrite_reasoning": "High",
        }
        self.assertEqual(pipeline.current_model_settings("m.gguf", values=changed), key)
        self.assertNotEqual(
            pipeline.current_model_settings("m.gguf", values={"llm_n_gpu_layers": 5}), key
        )

    def test_the_loaded_model_takes_the_new_choices(self):
        from ruinedfooocus.features.chat.model_profiles import ProfiledChatClient

        sent = []
        engine = SimpleNamespace(handle_chat_completions=lambda body, callback: sent.append(body))
        pipeline = pipeline_module().pipeline()
        pipeline.llm = ProfiledChatClient(engine, None, {"llm_sampling": {"temperature": 0.9}})
        pipeline.llm.handle_chat_completions({"messages": []})
        pipeline.use_request_settings({"llm_sampling": {"temperature": 0.2}})
        pipeline.llm.handle_chat_completions({"messages": []})
        self.assertEqual([body["temperature"] for body in sent], [0.9, 0.2])


class OnlyThoughtTests(TurnTests):
    def test_a_model_that_only_thought_is_asked_for_the_answer(self):
        class Thinker(Model):
            def handle_chat_completions(self, body, callback):
                if self.asked:
                    return super().handle_chat_completions(body, callback)
                self.asked.append(body)
                for delta, end in (
                    ({"reasoning_content": "It is 4520 mAh."}, None),
                    ({}, "length"),
                ):
                    callback({"choices": [{"index": 0, "delta": delta, "finish_reason": end}]})

        model = Thinker()
        answer = self.turn(model, [{"role": "user", "content": "Which battery?"}])
        self.assertIn("Yes.", str(answer))
        self.assertNotIn("token limit", str(answer))
        self.assertEqual(len(model.asked), 2)
        self.assertIn("It is 4520 mAh.", model.asked[1]["messages"][-1]["content"])

    def test_thoughts_that_loop_are_asked_for_the_answer_even_if_it_thinks_again(self):
        class Looper(Model):
            def handle_chat_completions(self, body, callback):
                self.asked.append(body)
                first = len(self.asked) == 1
                parts = ["Wait, let me check once more. "] * 100 if first else ["Now I know."]
                deltas = [{"reasoning_content": part} for part in parts]
                for delta in [*deltas, {"content": "It is blue."}]:
                    callback({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
                callback({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})

        model = Looper()
        answer = self.turn(model, [{"role": "user", "content": "Which colour?"}])
        self.assertIn("It is blue.", str(answer))
        self.assertEqual(len(model.asked), 2)
        self.assertLess(model.asked[1]["messages"][-1]["content"].count("once more"), 4)


class CatalogueTests(unittest.TestCase):
    def test_the_registry_is_read_once_for_the_whole_list(self):
        from ruinedfooocus.features.chat import llama_models
        from ruinedfooocus.features.models.model_registry import load_registry

        registry = load_registry()
        kind = type(registry)
        with patch.object(kind, "entries", autospec=True, side_effect=kind.entries) as entries:
            found = llama_models.model_catalogue()
        self.assertGreater(len(found), 5)
        self.assertEqual(entries.call_count, 1)


class DocumentContextTests(unittest.TestCase):
    def test_excerpts_fill_the_context_the_model_runs_with(self):
        from ruinedfooocus.features.chat.attachment_retrieval import Passage, add_references
        from ruinedfooocus.features.chat.context_usage import running_context

        found = [Passage("D1", "a.txt", n, n, "", "word " * 70) for n in range(1, 5)]
        auto, sizes = {"llm_n_ctx": 0}, {}
        for loaded in (2048, 100_000):
            engine = SimpleNamespace(runtime_snapshot={"effective": {"context": loaded}})
            context = running_context(engine, auto)
            self.assertEqual(context, loaded)
            messages = [{"role": "user", "content": "What?"}]
            sizes[loaded] = len(add_references(messages, found, {"llm_n_ctx": context}))
        self.assertLess(sizes[2048], sizes[100_000])
        self.assertEqual(running_context(None, auto), 8192)
        self.assertEqual(running_context(None, {"llm_n_ctx": 4096}), 4096)


class SamplingTests(unittest.TestCase):
    def test_the_defaults_are_the_pages(self):
        text = (ROOT / "frontend/src/components/chat/sampling.ts").read_text(encoding="utf-8")
        page = {k: float(v) for k, v in re.findall(r"^\s*(\w+): ([\d.]+),", text, re.M)}
        page.pop("max_tokens")
        self.assertEqual(page, chat.PAGE_SAMPLING)

    def test_only_what_the_user_moved_is_sent(self):
        page = {**chat.PAGE_SAMPLING, "messages": []}
        self.assertEqual(chat._chosen_sampling(ChatCompletionRequest(**page)), {})
        moved = ChatCompletionRequest(**{**page, "temperature": 0, "top_k": 0})
        self.assertEqual(chat._chosen_sampling(moved), {"temperature": 0, "top_k": 0})
        self.assertEqual(chat._chosen_sampling(ChatCompletionRequest(messages=[])), {})


class StopButtonTests(unittest.TestCase):
    def test_a_finished_turn_leaves_a_newer_ones_stop_alone(self):
        old, new = object(), object()
        with patch.dict(chat._ACTIVE_CHAT_JOBS, {("me",): new}, clear=True):
            chat._chat_ended(("me",), old)
            self.assertIs(chat._ACTIVE_CHAT_JOBS[("me",)], new)
            chat._chat_ended(("me",), new)
            self.assertEqual(chat._ACTIVE_CHAT_JOBS, {})


class ModelListTests(unittest.TestCase):
    def test_the_moe_state_is_not_the_whole_settings_file(self):
        import ruinedfooocus.app.state as shared

        with patch.dict(shared.settings.default_settings, {"a_private_setting": "x"}):
            state = chat.get_chat_models()["moe_cache"]
        self.assertIn("requested_share", state)
        self.assertNotIn("a_private_setting", state)


if __name__ == "__main__":
    unittest.main()
