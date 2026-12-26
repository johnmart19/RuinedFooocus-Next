"""An Editor run is in the Queue like any job: progress, result, failure and Stop."""

import unittest
from types import SimpleNamespace
from unittest import mock

from ruinedfooocus.server.routes import generation


class ListedJobTests(unittest.TestCase):
    def setUp(self):
        self.job = SimpleNamespace(task_id=990001, owner=("local", "test"), listed=False)
        self.addCleanup(generation._JOBS.pop, self.job.task_id, None)
        # The real worker needs ComfyUI; only its listener registration is used here.
        worker = SimpleNamespace(register_event_listener=lambda listener: None)
        for patch in (
            mock.patch.dict("sys.modules", {"ruinedfooocus.app.async_worker": worker}),
            mock.patch("ruinedfooocus.app.async_worker", worker, create=True),
            mock.patch.object(generation, "_LISTENER_INSTALLED", False),
            mock.patch.object(generation, "_ON_EVENT", None),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        sent = mock.patch.object(generation.ws_manager, "broadcast_sync")
        self.sent = sent.start()
        self.addCleanup(sent.stop)

    def record(self):
        return generation._JOBS[self.job.task_id]

    def events(self):
        return [call.args[0] for call in self.sent.call_args_list]

    def test_a_run_is_listed_and_finished_with_its_files(self):
        with generation.listed_job(self.job, origin="editor", checkpoint="a") as files:
            self.assertTrue(self.job.listed)
            self.assertEqual(
                (self.record()["status"], self.record()["origin"]), ("queued", "editor")
            )
            generation._ON_EVENT(
                self.job.task_id, "preview", (25, "step 1/4", None), self.job.owner
            )
            self.assertEqual(
                (self.record()["status"], self.record()["progress"]), ("running", 0.25)
            )
            files.append("missing.png")
        self.assertEqual(self.record()["status"], "completed")
        self.assertEqual(self.record()["images"][0]["filename"], "missing.png")
        self.assertEqual(self.events(), ["job.queued", "job.progress", "job.completed"])

    def test_a_failure_is_told_with_its_reason(self):
        with self.assertRaises(RuntimeError):
            with generation.listed_job(self.job, origin="editor"):
                raise RuntimeError("out of memory")
        self.assertEqual(
            (self.record()["status"], self.record()["error"]), ("failed", "out of memory")
        )
        self.assertFalse(generation.was_stopped(self.job))

    def test_a_stopped_run_stays_stopped(self):
        with self.assertRaises(RuntimeError):
            with generation.listed_job(self.job, origin="editor"):
                generation._mark_cancelled(self.job.task_id, self.job.owner)
                raise RuntimeError("Request cancelled.")
        self.assertTrue(generation.was_stopped(self.job))
        self.assertNotIn("job.failed", self.events())

    def test_a_stop_that_wakes_the_request_first_is_no_failure(self):
        with self.assertRaises(RuntimeError):
            with generation.listed_job(self.job, origin="editor"):
                raise RuntimeError("Request cancelled.")
        self.assertTrue(generation.was_stopped(self.job))
        self.assertNotIn("job.failed", self.events())

    def test_a_run_stopped_before_it_made_anything_is_never_done(self):
        """The worker says so with an empty result, often before the cancel is noted."""
        with generation.listed_job(self.job, origin="editor"):
            generation._ON_EVENT(self.job.task_id, "results", [], self.job.owner)
            self.assertEqual(self.record()["status"], "cancelled")
        self.assertNotIn("job.completed", self.events())


if __name__ == "__main__":
    unittest.main()
