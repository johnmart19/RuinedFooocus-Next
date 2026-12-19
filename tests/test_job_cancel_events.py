"""A cancelled job stays cancelled when the engine ends it with an interruption error."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.server.routes import generation


class CancelledJobEventTests(unittest.TestCase):
    def listener(self):
        captured = []
        worker = SimpleNamespace(register_event_listener=captured.append)
        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
            patch.object(generation, "_LISTENER_INSTALLED", False),
        ):
            generation._ensure_ws_listener()
        return captured[0]

    def run_job(self, status, events):
        on_event = self.listener()
        record = {"status": status, "owner": "me"}
        with (
            patch.dict(generation._JOBS, {7: record}, clear=False),
            patch.object(generation.ws_manager, "broadcast_sync") as broadcast,
        ):
            for flag, product in events:
                on_event(7, flag, product, "me")
        return record, [call.args[0] for call in broadcast.call_args_list]

    def test_comfyuis_interruption_error_keeps_the_job_cancelled(self):
        record, sent = self.run_job(
            "cancelled",
            [("error", "WorkflowError: execution_interrupted"), ("results", [])],
        )
        self.assertEqual(record["status"], "cancelled")
        self.assertNotIn("job.failed", sent)

    def test_an_error_result_after_cancel_is_ignored(self):
        record, sent = self.run_job("cancelled", [("results", {"error": "interrupted"})])
        self.assertEqual(record["status"], "cancelled")
        self.assertEqual(sent, [])

    def test_a_real_failure_still_fails(self):
        record, sent = self.run_job("running", [("error", "out of memory"), ("results", [])])
        self.assertEqual(record["status"], "failed")
        self.assertIn("job.failed", sent)

    def test_a_late_progress_event_never_revives_a_cancelled_job(self):
        record, sent = self.run_job(
            "cancelled", [("preview", (50, "Step 5", None)), ("results", [])]
        )
        self.assertEqual(record["status"], "cancelled")
        self.assertEqual(sent, [])

    def test_a_queue_cancel_marks_and_announces_once(self):
        record, sent = self.run_job("queued", [("cancelled", {"error": "stopped"})])
        self.assertEqual(record["status"], "cancelled")
        self.assertEqual(sent, ["job.cancelled"])
        record, sent = self.run_job("completed", [("cancelled", {"error": "stopped"})])
        self.assertEqual(record["status"], "completed")
        self.assertEqual(sent, [])

    def test_events_before_the_record_exists_are_kept_for_it(self):
        on_event = self.listener()
        with patch.dict(generation._EARLY, {}, clear=True):
            on_event(9, "results", {"error": "offline"}, "me")
            self.assertEqual(generation._EARLY[9], [("results", {"error": "offline"}, "me")])


class RegistryEndTests(unittest.TestCase):
    def setUp(self):
        from ruinedfooocus.app.resource_lifecycle import JobRegistry

        self.registry = JobRegistry()
        self.told = []
        self.registry.announce = lambda *event: self.told.append(event)
        self.owner = ("ui", "local", "x")

    def test_a_queued_job_cancelled_is_announced(self):
        item = self.registry.create(owner=self.owner)
        self.assertTrue(self.registry.cancel(item.task_id, owner=self.owner))
        self.assertEqual([event[1] for event in self.told], ["cancelled"])

    def test_a_finished_job_cannot_be_cancelled(self):
        item = self.registry.create(owner=self.owner)
        item.started = True
        self.registry.publish(item.task_id, "results", ["done.png"])
        self.registry.finish(item)
        self.assertFalse(self.registry.cancel(item.task_id, owner=self.owner))
        self.assertFalse(item.cancelled.is_set())

    def test_stranded_jobs_fail_with_an_announcement(self):
        item = self.registry.create(owner=self.owner)
        self.registry.enqueue(item, {})
        self.registry.fail_ready("worker stopped")
        self.assertEqual(self.told[0][1:3], ("results", {"error": "worker stopped"}))

    def test_another_sessions_job_raises_for_the_worker_to_refuse(self):
        # async_worker.interrupt_processing turns these into False (no HTTP 500).
        item = self.registry.create(owner=("ui", "guest", "g"))
        with self.assertRaises(PermissionError):
            self.registry.cancel(item.task_id, owner=self.owner)
        with self.assertRaises(ValueError):
            self.registry.cancel(10**9, owner=self.owner)


class AudioCppStopTests(unittest.TestCase):
    def test_stop_ends_a_blocking_request(self):
        import threading

        from ruinedfooocus.backends.audiocpp import server

        release = threading.Event()

        def slow_post(*args, **kwargs):
            release.wait(5)
            raise ConnectionError("server stopped")

        stopped = []
        with (
            patch("requests.post", side_effect=slow_post),
            patch.object(server, "stop", side_effect=lambda: stopped.append(1) or release.set()),
        ):
            with self.assertRaises(InterruptedError):
                server._post("http://127.0.0.1:1/v1/tasks/run", {}, cancelled=lambda: True)
        self.assertEqual(stopped, [1])


if __name__ == "__main__":
    unittest.main()
