"""Memory, connections and child programs that must not stay behind."""

import asyncio
from concurrent.futures import Future
import gc
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from ruinedfooocus.app import resource_lifecycle as lifecycle
from ruinedfooocus.server import security_policy
from ruinedfooocus.server.ws import MAX_PENDING, WebSocketManager


class JobMemoryTests(unittest.TestCase):
    def test_unload_all_also_drops_the_background_removal_model(self):
        from ruinedfooocus.features.image_processing import native_background

        # A picture's pipeline keeps one too, for a prompt with a transparent background.
        for kinds in (["rembg"], ["sdxl", "comfy_template"]):
            selected = SimpleNamespace(pipeline_type=kinds, _native_background=("file", object()))
            with patch.object(native_background, "clear_model") as clear:
                lifecycle._clear_utility_models(selected)
            clear.assert_called_once_with(selected)
        with patch.object(native_background, "clear_model") as clear:
            lifecycle._clear_utility_models(SimpleNamespace(pipeline_type=["sdxl"]))
        clear.assert_not_called()

    def test_sound_played_meanwhile_is_not_kept_with_the_job(self):
        registry = lifecycle.JobRegistry()
        item = registry.create(owner=("ui", "local", "a"))
        for index in range(5):
            self.assertTrue(registry.publish(item.task_id, "audio_chunk", {"index": index}))
        registry.publish(item.task_id, "results", ["song.wav"])
        self.assertEqual([flag for flag, _ in item.events], ["results"])

    def test_a_finished_request_is_let_go_at_once(self):
        from ruinedfooocus.app.api_runtime import Job

        class Request:  # Holds the messages and their pictures in the real thing.
            def __call__(self, job, task_id):
                return {"ok": True}

        registry = lifecycle.JobRegistry()
        for end in (lambda job: job.run(1), lambda job: job.cancelled.set()):
            request = Request()
            job = Job(request)
            item = registry.create(owner=job.owner, cancelled=job.cancelled)
            item.external = job
            kept, whole = weakref.ref(request), weakref.ref(job)
            del request
            gc.disable()  # The last jobs stay listed, and the collector comes rarely.
            try:
                end(job)
                registry.finish(item)
                del job
                self.assertIsNone(kept())
                self.assertIsNone(whole())
            finally:
                gc.enable()
            item.cancelled.set()  # A late Stop has nothing left to call.

    def test_unload_all_also_reaches_the_pipelines_of_other_services(self):
        chat = SimpleNamespace(pipeline_type=["llama"])
        upscale = SimpleNamespace(
            pipeline_type=["upscale"], upscaler_model=object(), upscaler_file_signature="x"
        )
        depth = SimpleNamespace(pipeline_type=["depth_utility"])
        state = SimpleNamespace(state={"pipeline": chat})
        from ruinedfooocus.features.image_processing import still_image_utilities

        with (
            patch.dict(lifecycle._PIPELINES, {"chat": chat, "upscale": upscale, "image": depth}),
            patch.dict(
                sys.modules,
                {"ruinedfooocus.app.state": state, "comfy.model_management": None},
            ),
            patch.object(still_image_utilities, "clear_model") as cleared,
        ):
            lifecycle._release_image_models()
        self.assertIsNone(upscale.upscaler_model)
        self.assertIsNone(upscale.upscaler_file_signature)
        cleared.assert_called_once_with(depth)


class ConnectionMemoryTests(unittest.TestCase):
    @staticmethod
    def _socket(send):
        socket = SimpleNamespace(client=None, closed=[])

        async def accept():
            pass

        async def close(code):
            socket.closed.append(code)

        socket.accept, socket.close, socket.send_json = accept, close, send
        return socket

    def test_a_page_that_reads_nothing_misses_old_sound_but_no_results(self):
        async def run():
            manager = WebSocketManager()
            client = await manager.connect(self._socket(None), ("ui", "local", "a"))
            client.push({"type": "job.completed", "payload": {"job_id": 1}})
            for index in range(MAX_PENDING * 2):
                client.push({"type": "job.audio", "payload": {"job_id": 2, "index": index}})
            return client.pending

        pending = asyncio.run(run())
        self.assertEqual(len(pending), MAX_PENDING)
        self.assertEqual(pending[0]["type"], "job.completed")
        self.assertEqual(pending[-1]["payload"]["index"], MAX_PENDING * 2 - 1)

    def test_a_failed_send_ends_the_connection(self):
        async def send(_message):
            raise TypeError("not JSON")

        async def run():
            manager = WebSocketManager()
            client = await manager.connect(self._socket(send), ("ui", "local", "a"))
            client.push({"type": "job.completed", "payload": object()})
            await asyncio.wait_for(manager.send_loop(client), 5)
            return manager.client_count(), client.websocket.closed

        self.assertEqual(asyncio.run(run()), (0, [1011]))


class SignInMemoryTests(unittest.TestCase):
    def test_asking_and_old_failures_leave_nothing(self):
        throttle = security_policy.LoginThrottle()
        for number in range(50):
            self.assertEqual(throttle.wait_seconds(f"name {number}"), 0)
        self.assertEqual(throttle._failures, {})
        with patch.object(security_policy.time, "monotonic", return_value=0.0):
            throttle.failed("old")
        with patch.object(security_policy.time, "monotonic", return_value=1000.0):
            for _ in range(throttle.LIMIT):
                throttle.failed("new")
            self.assertEqual(list(throttle._failures), ["new"])
            self.assertGreater(throttle.wait_seconds("new"), 0)

    def test_a_long_name_takes_no_more_room(self):
        key = security_policy._name_key("10.0.0.1", "A" * 100_000)
        self.assertLess(len(key), 100)
        self.assertEqual(key, security_policy._name_key("10.0.0.1", " " + "a" * 100_000))


class IdleReleaseTests(unittest.TestCase):
    def test_a_job_that_still_downloads_does_not_keep_the_models_in_vram(self):
        registry = lifecycle.JobRegistry()
        self.assertFalse(registry.computing())
        item = registry.create(owner=("ui", "local", "a"))
        self.assertTrue(registry.computing())  # Not known yet what it needs.
        item.preparation = Future()
        self.assertFalse(registry.computing())
        registry.enqueue(item, {})  # Its files are here.
        self.assertTrue(registry.computing())
        registry.take()
        self.assertTrue(registry.computing())
        registry.finish(item)
        self.assertFalse(registry.computing())


class DownloadEntryTests(unittest.TestCase):
    def test_files_that_start_together_share_one_entry_and_it_ends(self):
        from ruinedfooocus.server.routes import models

        begin, entries = models.begin_managed_download, []
        together = threading.Barrier(4)

        def slow(*args, **kwargs):
            entries.append(begin(*args, **kwargs))
            threading.Event().wait(0.05)
            return entries[-1]

        def file(report):
            together.wait(5)
            report({"done": 1, "total": 2})

        with patch.object(models, "begin_managed_download", side_effect=slow):
            with models.managed_job_download("Files", threading.Event()) as report:
                files = [threading.Thread(target=file, args=(report,)) for _ in range(4)]
                for thread in files:
                    thread.start()
                for thread in files:
                    thread.join()
        self.assertEqual(len(entries), 1)
        with models._DOWNLOADS_LOCK:
            self.assertEqual(models._DOWNLOADS.pop(entries[0][0])["status"], "completed")


class DisplayCopyTests(unittest.TestCase):
    def test_only_old_display_copies_above_the_limit_go(self):
        from ruinedfooocus.features.image_processing import native_image_formats as formats

        with tempfile.TemporaryDirectory() as name:
            folder, now = Path(name), 1_000_000_000
            for file, age in (("oldest", 9), ("old", 5), ("today", 0)):
                path = folder / f"{file}.png"
                path.write_bytes(b"x" * 100)
                os.utime(path, (now - age * 86400, now - age * 86400))
            with patch.object(formats.time, "time", return_value=now):
                with patch.object(formats, "PREVIEWS_MAX_BYTES", 250):
                    formats._prune_previews(folder)
                self.assertEqual({p.stem for p in folder.iterdir()}, {"old", "today"})
                with patch.object(formats, "PREVIEWS_MAX_BYTES", 10):
                    formats._prune_previews(folder)
                self.assertEqual({p.stem for p in folder.iterdir()}, {"today"})


class ChildProgramTests(unittest.TestCase):
    def test_the_next_chat_load_forgets_the_servers_that_ended(self):
        from ruinedfooocus.backends.llama import llama_server

        ended = SimpleNamespace(poll=lambda: 0)
        running = SimpleNamespace(poll=lambda: None)
        with tempfile.TemporaryDirectory() as name:
            logs = {Path(name) / "a.log": ended, Path(name) / "b.log": running}
            with patch.dict(llama_server.LIVE_LOGS, logs, clear=True):
                llama_server.prune_server_logs(Path(name) / "server-1.log")
                self.assertEqual(list(llama_server.LIVE_LOGS.values()), [running])

    def test_sculta_is_tied_to_rf_and_leaves_no_thread(self):
        from ruinedfooocus.backends.sculta import runner

        jobs = []
        start = runner.start_process

        def watched(*args, **kwargs):
            process, job = start(*args, **kwargs)
            jobs.append(job)
            return process, job

        before = threading.active_count()
        with patch.object(runner, "start_process", side_effect=watched):
            code, output = runner._execute(
                [sys.executable, "-c", "print('done')"], ".", "leak", 60, lambda: False, None
            )
        self.assertEqual((code, output.strip()), (0, "done"))
        self.assertEqual(threading.active_count(), before)
        if os.name == "nt":
            self.assertIsNone(jobs[0].handle)


if __name__ == "__main__":
    unittest.main()
