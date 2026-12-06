"""A real Chat turn stops on request and asks the chosen vision model when it cannot see."""

from contextlib import nullcontext
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from PIL import Image

from ruinedfooocus.features.chat import llama_vision
from ruinedfooocus.features.chat.chat_tools import IMAGE_TOOL_GUIDANCE
from ui_test_helpers import function_from

VISION = {
    name: getattr(llama_vision, name)
    for name in (
        "attach_image",
        "attach_image_feedback",
        "attach_reviewer_observation",
        "request_text",
        "review_messages",
        "image_tool_history",
        "requested_vision",
    )
}


class StopTurn(Exception):
    pass


class ChatTurnTests(unittest.TestCase):
    def setUp(self):
        self.capability = {"available": False}
        self.requests = []
        self.streaming = False
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.image = Path(folder.name) / "reference.png"
        Image.new("RGB", (8, 8), (200, 30, 30)).save(self.image)

    def run_turn(
        self, gen_data, *, reference=None, vision_projector=None, interrupt=None, settings=None
    ):
        def complete(request, callback):
            self.requests.append(request)
            self.streaming = True
            callback({"choices": [{"delta": {"content": "an answer"}}]})
            self.streaming = False

        self.worker = SimpleNamespace(add_result=Mock(), check_interrupt=interrupt or Mock())
        self.pipeline = SimpleNamespace(
            llm=SimpleNamespace(
                reasoning_state=lambda request: {}, handle_chat_completions=complete
            ),
            model_settings="fixture",
            current_model_settings=lambda *a, **kw: "fixture",
            vision_projector=vision_projector,
            embeddings=None,
            embeddings_hash="[]",
            image_tool_capability=Mock(return_value=self.capability),
            inspect_image=Mock(return_value="A girl holds a red umbrella."),
        )
        process = function_from(
            "ruinedfooocus/features/chat/llama_pipeline.py",
            "process",
            {
                "DEFAULT_MODEL": "chat.gguf",
                "settings": SimpleNamespace(default_settings=settings or {}),
                "worker": self.worker,
                "selected_image_reference": lambda *a: (reference, "a girl in the rain"),
                "json": json,
                "re": re,
                "TimeIt": lambda *a: nullcontext(),
                "transient_vision_messages": lambda messages: messages,
                "IMAGE_TOOL_GUIDANCE": IMAGE_TOOL_GUIDANCE,
                "Path": Path,
                **VISION,
            },
        )
        data = {
            "task_id": 1,
            "model": "chat.gguf",
            "system": "You are Mira.",
            "history": [{"role": "user", "content": "what is she holding?"}],
            "_chat_preparation": SimpleNamespace(vision=False, settings={}),
        } | gen_data
        return process(self.pipeline, data)

    def test_stop_ends_a_plain_reply_while_it_streams(self):
        def interrupt(_data):
            if self.streaming:
                raise StopTurn

        # No attachments, no image: the plain turn must still check Stop per chunk.
        with self.assertRaises(StopTurn):
            self.run_turn({}, interrupt=Mock(side_effect=interrupt))
        self.assertEqual(len(self.requests), 1)

    def test_a_model_without_vision_asks_the_chosen_vision_model(self):
        for include_system in (False, True):
            with self.subTest(include_system=include_system):
                self.requests.clear()
                reply = self.run_turn(
                    {
                        "vision_enabled": True,
                        "image_source": "Previous generated image",
                        "_review_preparation": object(),
                        "vision_model": "reviewer.gguf",
                        "vision_include_system": include_system,
                    },
                    reference=str(self.image),
                )
                self.assertEqual(reply, "an answer")
                review, reviewer, original, _data = self.pipeline.inspect_image.call_args.args
                self.assertEqual((reviewer, original), ("reviewer.gguf", "chat.gguf"))
                context = review[1]["content"][0]["text"]
                self.assertIn("User request: what is she holding?", context)
                self.assertEqual("You are Mira." in context, include_system)
                # The observation reaches this turn, ahead of the user's own request.
                newest = self.requests[0]["messages"][-1]["content"]
                self.assertIn("A girl holds a red umbrella.", newest)
                self.assertTrue(newest.endswith("what is she holding?"))

    def test_a_model_that_sees_gets_the_image_without_a_reviewer(self):
        self.run_turn(
            {
                "vision_enabled": True,
                "image_source": "Previous generated image",
                "_review_preparation": object(),
                "vision_model": "reviewer.gguf",
            },
            reference=str(self.image),
            vision_projector="mmproj.gguf",
        )
        self.pipeline.inspect_image.assert_not_called()
        content = self.requests[0]["messages"][-1]["content"]
        self.assertTrue(any(part.get("type") == "image_url" for part in content))

    def test_the_history_window_starts_on_a_user_message(self):
        history = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "second answer"},
            {"role": "user", "content": "third"},
        ]
        # Two messages would start on an assistant reply; templates need user first.
        self.run_turn({"history": history}, settings={"llm_chat_history": 2})
        messages = self.requests[0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertEqual(messages[1]["content"], "third")
        self.requests.clear()
        self.run_turn({"history": history}, settings={"llm_chat_history": 3})
        self.assertEqual(
            [m["content"] for m in self.requests[0]["messages"][1:]],
            ["second", "second answer", "third"],
        )

    def test_a_generated_image_replays_as_a_tool_call_followed_by_the_reply(self):
        from threading import Event
        from unittest.mock import patch

        from ruinedfooocus.features.chat.chat_tools import (
            ChatPermissionSession,
            ImageToolContext,
        )

        owner = ("ui-login", "owner", "login-cookie-a", "same-gradio-session")
        url = "/gradio_api/file=outputs/fox.png"
        self.addCleanup(llama_vision._generated_prompts.pop, url, None)
        self.addCleanup(llama_vision._generated_images.pop, url, None)
        llama_vision.remember_image(url, self.image, "a fox in snow")
        self.capability = {"available": True, "binding": "fixture"}
        permissions = ChatPermissionSession().capture(owner, enable_image_generation=True)
        history = [
            {"role": "user", "content": "draw a fox"},
            {"role": "assistant", "content": f"Here it is. ![Image]({url})"},
            {"role": "user", "content": "make it red"},
        ]
        with patch(
            "ruinedfooocus.app.resource_lifecycle.require_compute_owner",
            return_value=SimpleNamespace(owner=owner, cancelled=Event()),
        ):
            self.run_turn(
                {
                    "history": history,
                    "enable_image_tools": True,
                    "enable_image_generation": True,
                    "image_tool_intent": "run",
                    "_chat_tool_permissions": permissions,
                    "_image_tool_context": ImageToolContext(
                        owner, "run", {}, permissions=permissions
                    ),
                }
            )
        messages = self.requests[0]["messages"]
        self.assertEqual(
            [m["role"] for m in messages],
            ["system", "user", "assistant", "tool", "assistant", "user"],
        )
        call = messages[2]["tool_calls"][0]["function"]
        self.assertEqual(json.loads(call["arguments"]), {"prompt": "a fox in snow"})
        # The reply that came with the image stays, without the image link.
        self.assertEqual(messages[4]["content"], "Here it is.")


if __name__ == "__main__":
    unittest.main()
