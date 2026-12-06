"""The built Chat panel wires its controls to the events that keep them current."""

import unittest
from unittest.mock import Mock, patch

import gradio as gr

import test_chat_image_ui_events as fixture


class ChatPanelWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harness = fixture.ChatImageUiEventsTests(methodName="run")
        cls.app = harness.make_ui()[0]

    def component(self, kind, key):
        """Labels are translation records; match their catalogue key."""
        return next(
            block
            for block in self.app.blocks.values()
            if isinstance(block, kind) and f'"ruinedfooocus.chat.{key}"' in str(block.label)
        )

    def function(self, name):
        return next(fn for fn in self.app.fns.values() if getattr(fn.fn, "__name__", None) == name)

    def then(self, fn):
        return next(other for other in self.app.fns.values() if other.trigger_after == fn._id)

    def test_include_system_prompt_follows_vision_and_the_image_source(self):
        include = self.component(gr.Checkbox, "include_system_prompt")
        vision = self.component(gr.Checkbox, "model_vision")
        source = self.component(gr.Dropdown, "image_source")
        fn = next(fn for fn in self.app.fns.values() if fn.outputs == [include])
        self.assertEqual(
            {(target, event) for target, event in fn.targets},
            {(vision._id, "change"), (source._id, "change")},
        )
        update = fn.fn(True, "New image")
        self.assertFalse(update["visible"])
        self.assertTrue(fn.fn(True, "Previous generated image")["visible"])
        self.assertFalse(fn.fn(False, "Previous generated image")["visible"])

    def test_a_finished_download_is_selected_under_installed_before_the_list_refreshes(self):
        download = self.function("download_model")
        installed = self.then(download)
        self.assertEqual(installed.fn.__name__, "installed_view")
        self.assertEqual(self.then(installed).fn.__name__, "refresh_model_browser")
        self.assertEqual(installed.inputs, installed.outputs)
        cells = dict(zip(installed.fn.__code__.co_freevars, installed.fn.__closure__, strict=True))
        saved = {name: cell.cell_contents for name, cell in cells.items()}
        self.addCleanup(
            lambda: [setattr(cells[name], "cell_contents", value) for name, value in saved.items()]
        )
        installed_file = "D:/models/llm/Family-Q4_K_M.gguf"
        catalogue = Mock(return_value={"Family": [("Q4_K_M", installed_file)]})
        catalogue.invalidate = Mock()
        cells["model_catalogue"].cell_contents = catalogue
        cells["model_roots"].cell_contents = lambda: []
        with patch(
            "ruinedfooocus.features.chat.model_browser.catalogue_local_file",
            side_effect=lambda value, *_: installed_file if value else None,
        ):
            # The Hub key it was downloaded under becomes the installed file's entry.
            self.assertEqual(
                installed.fn("Download", "Family", "hub:Family/Q4_K_M"),
                ("Local models", "Family", installed_file),
            )
            catalogue.invalidate.assert_called_once()
            # Nothing was downloaded: the current view stays as it is.
            self.assertEqual(installed.fn("Download", "Family", None), ("Download", "Family", None))


class ChatTurnOutcomeTests(unittest.TestCase):
    def setUp(self):
        import warnings

        self.enterContext(warnings.catch_warnings())
        warnings.simplefilter("ignore")
        self.harness = fixture.ChatImageUiEventsTests(methodName="run")
        self.app, _workspace, self.submit, _button, _result = self.harness.make_ui()
        self.history = next(
            component
            for component in self.submit.inputs
            if component.stateful and isinstance(component.value, list)
        )

    def test_a_turn_without_a_reply_leaves_no_lone_user_message(self):
        self.harness.events = [("results", {"error": "The model stopped responding."})]
        state, replies = self.harness.submit(self.app, self.submit)
        self.assertEqual(state[self.history._id], [])
        # The unanswered message goes back into the box to be sent again.
        restored = [
            value
            for reply in replies
            for component, value in zip(self.submit.outputs, reply["data"], strict=False)
            if isinstance(component, gr.Textbox) and isinstance(value, dict)
        ]
        self.assertIn("A literal message", [update.get("value") for update in restored])
        self.harness.events = [("results", "ordinary reply")]
        state, _ = self.harness.submit(self.app, self.submit)
        self.assertEqual(
            [message["role"] for message in state[self.history._id]], ["user", "assistant"]
        )

    def test_stop_interrupts_the_plain_reply_of_this_session(self):
        stop = next(
            fn.fn
            for fn in self.app.fns.values()
            if getattr(fn.fn, "__name__", None) == "stop_plain_reply"
        )
        interrupt = self.harness.worker.interrupt_processing
        for session, interrupted in (("another-browser", False), ("chat-fixture", True)):
            with self.subTest(session=session):
                interrupt.reset_mock()

                async def press_stop(state, reply, session=session):
                    if reply["is_generating"]:
                        stop(gr.Request(session_hash=session))

                # A preview keeps the turn streaming so Stop arrives while it runs.
                self.harness.events = [("preview", "partial"), ("results", "ordinary reply")]
                self.harness.submit(self.app, self.submit, after_step=press_stop)
                if interrupted:
                    self.assertTrue(interrupt.called)
                    # Only this turn's task, the one this session just sent.
                    task = len(self.harness.sent)
                    self.assertEqual({call.args for call in interrupt.call_args_list}, {(task,)})
                else:
                    interrupt.assert_not_called()


if __name__ == "__main__":
    unittest.main()
