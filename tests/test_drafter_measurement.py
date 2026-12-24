"""Find fastest: it measures the chosen model, and one that never ran frees the button."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from ruinedfooocus.backends.llama import drafter_bench
from ruinedfooocus.server.routes import chat


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.events = []
        self.worker = SimpleNamespace(register_event_listener=lambda listener: None)
        for item in (
            patch.dict(drafter_bench.STATE, {"running": False, "error": None}),
            patch.object(chat, "_CHAT_LISTENER_INSTALLED", False),
            patch.object(chat, "_CHAT_ON_EVENT", None),
            patch.dict(chat._CHAT_TASKS, clear=True),
            patch.object(chat, "current_request_owner", return_value=("ui",)),
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": self.worker}),
            patch("ruinedfooocus.app.async_worker", self.worker, create=True),
            patch(
                "ruinedfooocus.features.chat.llama_models.local_models",
                return_value={"m.gguf": "D:/models/m.gguf"},
            ),
            patch.object(
                chat.ws_manager,
                "broadcast_sync",
                side_effect=lambda kind, data, owner=None: self.events.append(kind),
            ),
        ):
            item.start()
            self.addCleanup(item.stop)

    def start(self, add_task):
        self.worker.add_task = add_task
        return chat.start_drafter_benchmark(
            chat.DrafterBenchRequest(model="m.gguf"), SimpleNamespace()
        )

    def test_the_chosen_model_is_prepared(self):
        self.start(lambda data: self.sent.append(data) or 5)
        self.assertEqual(self.sent[0]["model"], "D:/models/m.gguf")
        self.assertTrue(drafter_bench.STATE["running"])

    def test_one_stopped_while_it_waited_can_be_started_again(self):
        task = self.start(lambda data: 5)["task_id"]
        chat._CHAT_ON_EVENT(task, "cancelled", {"error": "The operation was stopped."}, ("ui",))
        self.assertFalse(drafter_bench.STATE["running"])
        self.assertEqual(drafter_bench.STATE["error"], "The operation was stopped.")
        self.start(lambda data: 6)

    def test_a_finished_one_reports_that_no_model_is_loaded(self):
        task = self.start(lambda data: 5)["task_id"]
        drafter_bench.STATE["running"] = False
        chat._CHAT_ON_EVENT(task, "results", {"drafter_bench": {}}, ("ui",))
        self.assertEqual(self.events, ["chat.model_unloaded"])

    def test_one_that_could_not_be_queued_does_not_stay_running(self):
        for error, raised in ((RuntimeError("full"), HTTPException), (OSError("disk"), OSError)):
            with self.subTest(error=error):

                def refuse(data, error=error):
                    raise error

                with self.assertRaises(raised):
                    self.start(refuse)
                self.assertFalse(drafter_bench.STATE["running"])

    def test_the_engine_ends_with_rf(self):
        closed = []
        process = SimpleNamespace(poll=lambda: 1, terminate=lambda: None, wait=lambda timeout: 0)
        job = SimpleNamespace(close=lambda: closed.append(True))
        with patch.object(drafter_bench, "start_process", return_value=(process, job)):
            self.assertIsNone(drafter_bench._measure("x", {}, [], lambda: None))
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
