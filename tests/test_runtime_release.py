"""One heavy runtime at a time, Free GPU memory, and ComfyUI freed between media."""

from concurrent.futures import CancelledError
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from ruinedfooocus.app import resource_lifecycle as lifecycle
from ruinedfooocus.features.generation import pipelines


class FakeAudioServer:
    def __init__(self, running=True, busy=False):
        self._running, self._busy, self.stopped = running, busy, 0

    def running(self):
        return self._running

    def busy(self):
        return self._busy

    def stop(self):
        self.stopped += 1
        self._running = False


class FakeChat:
    pipeline_type = ["llama"]

    def __init__(self):
        self.llm = object()
        self.unloads = 0

    def unload(self):
        self.unloads += 1
        self.llm = None


def _item():
    return lifecycle.WorkItem(
        lifecycle.JobIdentity(99, "job-token", ("ui", "local")), threading.Event()
    )


class RuntimeReleaseTests(unittest.TestCase):
    def setUp(self):
        self.audio = FakeAudioServer()
        self.chat = FakeChat()
        for item in (
            patch.dict(sys.modules, {"ruinedfooocus.backends.audiocpp.server": self.audio}),
            patch.dict(lifecycle._PIPELINES, {"chat": self.chat}, clear=True),
            patch.object(lifecycle, "_release_image_models", return_value=True),
        ):
            item.start()
            self.addCleanup(item.stop)

    def test_audio_is_stopped_unless_in_use(self):
        self.audio._busy = True
        self.assertFalse(lifecycle.release_audio_runtime())
        self.audio._busy = False
        self.assertTrue(lifecycle.release_audio_runtime())
        self.assertEqual(self.audio.stopped, 1)
        self.assertFalse(lifecycle.release_audio_runtime())  # Already stopped.

    def test_chat_model_is_unloaded_once(self):
        self.assertTrue(lifecycle.release_chat_runtime())
        self.assertFalse(lifecycle.release_chat_runtime())
        self.assertEqual(self.chat.unloads, 1)

    def test_leaving_the_image_service_stops_audio_cpp(self):
        with patch.object(lifecycle, "_release_native"):
            lifecycle._release_service("image")
        self.assertEqual(self.audio.stopped, 1)

    def test_an_image_job_unloads_chat_unless_it_is_kept(self):
        state = {"pipeline": self.chat}
        with (
            patch.object(lifecycle, "_release_native"),
            patch.object(lifecycle, "_RESIDENT", None),
            lifecycle.service_scope("chat", state, item=_item()),
        ):
            with lifecycle.keep_loaded("chat"):
                with lifecycle.service_scope("image", state, item=_item()):
                    self.assertEqual(self.chat.unloads, 0)
            self.assertIs(state["pipeline"], self.chat)
            with lifecycle.service_scope("image", state, item=_item()):
                self.assertEqual(self.chat.unloads, 1)

    def _leave_chat_with(self, error, inner=None):
        state = {"pipeline": self.chat}
        with (
            patch.object(lifecycle, "_release_native"),
            patch.object(lifecycle, "_RESIDENT", None),
            self.assertRaises(type(error)),
        ):
            try:
                with lifecycle.service_scope("chat", state, item=_item()):
                    if inner:
                        with (
                            lifecycle.keep_loaded("chat"),
                            lifecycle.service_scope(inner, state, item=_item()),
                        ):
                            raise error
                    raise error
            finally:
                resident = lifecycle._RESIDENT
        return resident

    def test_stop_keeps_the_chat_model_loaded(self):
        class InterruptProcessingException(BaseException):
            """As ComfyUI declares it."""

        for error in (InterruptProcessingException(), CancelledError()):
            for inner in (None, "image"):
                with self.subTest(error=type(error).__name__, inner=inner):
                    self.assertEqual(self._leave_chat_with(error, inner), "chat")
                    self.assertEqual(self.chat.unloads, 0)
                    self.assertIs(lifecycle.service_pipeline("chat"), self.chat)

    def test_a_fault_still_unloads_the_chat_model(self):
        self.assertIsNone(self._leave_chat_with(RuntimeError("driver")))
        self.assertEqual(self.chat.unloads, 1)

    def test_free_gpu_memory_releases_every_runtime(self):
        self.assertEqual(lifecycle.release_all(), ["chat", "audio.cpp", "comfy"])
        self.assertEqual((self.chat.unloads, self.audio.stopped), (1, 1))
        self.assertIsNone(lifecycle._RESIDENT)

    def test_what_the_collector_frees_goes_back_to_the_card(self):
        class Tensor:
            def __init__(self):
                self.itself = self  # As in a node's output: only the collector frees it.

        tensor = Tensor()
        alive, seen = weakref.ref(tensor), []
        del tensor
        native = SimpleNamespace(soft_empty_cache=lambda: seen.append(alive()))
        with patch.dict(sys.modules, {"comfy.model_management": native}):
            lifecycle.release_all()
        self.assertEqual(seen, [None])

    def test_the_worker_hands_back_its_ram_once_after_a_release(self):
        asked = []
        torch = SimpleNamespace(empty=asked.append)
        native = SimpleNamespace(soft_empty_cache=lambda: None)
        memory = lifecycle.WorkerMemory()
        with (
            patch.object(lifecycle, "worker_memory", memory),
            patch.dict(sys.modules, {"comfy.model_management": native, "torch": torch}),
        ):
            memory.hand_back()  # Nothing was released yet.
            self.assertEqual(asked, [])
            lifecycle.release_all()
            memory.hand_back()
            once = len(asked)
            memory.hand_back()
        self.assertGreater(once, 1000)
        self.assertEqual(len(asked), once)

    def test_free_gpu_memory_waits_for_the_running_job(self):
        with lifecycle.admission.lease(_item()):
            with self.assertRaises(lifecycle.ComputeBusy):
                lifecycle.release_all()
        self.assertEqual((self.chat.unloads, self.audio.stopped), (0, 0))

    def test_free_gpu_memory_never_waits_behind_a_job_that_just_started(self):
        # A job takes the domain between release_all's check and its lease.
        class LateHeld(dict):
            first = True

            def get(self, key, default=None):
                if self.first:
                    self.first = False
                    return None
                return super().get(key, default)

        with lifecycle.admission.lease(_item()):
            held = LateHeld(lifecycle.admission.held)
            with patch.object(lifecycle.admission, "held", held):
                with self.assertRaises(lifecycle.ComputeBusy):
                    lifecycle.release_all()
        self.assertEqual((self.chat.unloads, self.audio.stopped), (0, 0))

    def test_endpoint_reports_and_refuses_while_busy(self):
        from fastapi import HTTPException

        from ruinedfooocus.server.routes import system

        with patch("ruinedfooocus.server.ws.ws_manager.broadcast_sync") as broadcast:
            reply = system.unload_models()
        self.assertEqual(reply["unloaded"], ["chat", "audio.cpp", "comfy"])
        # What the device still holds afterwards (None without a GPU).
        self.assertIn("gpu_memory", reply)
        broadcast.assert_called_once_with("chat.model_unloaded", {"task_id": None})
        with lifecycle.admission.lease(_item()):
            with self.assertRaises(HTTPException) as caught:
                system.unload_models()
        self.assertEqual(caught.exception.status_code, 409)


class MediaSwitchTests(unittest.TestCase):
    def setUp(self):
        self.releases = []
        for item in (
            patch.dict(pipelines._LAST_RUNTIME, {"key": None}),
            patch.dict(sys.modules, {"comfy.model_management": SimpleNamespace()}),
            patch(
                "ruinedfooocus.backends.comfy.workflow_runner.release",
                side_effect=lambda: self.releases.append(True),
            ),
            patch(
                "ruinedfooocus.features.generation.comfy_templates.safe_template_kind",
                side_effect=lambda template_id: template_id.split("_")[0],
            ),
        ):
            item.start()
            self.addCleanup(item.stop)

    @staticmethod
    def template(template_id):
        return SimpleNamespace(pipeline_type=["sdxl", "comfy_template"], template_id=template_id)

    def run_jobs(self, *selected):
        return [pipelines.release_on_runtime_change(item) for item in selected]

    def test_same_workload_keeps_its_models(self):
        jobs = [self.template("image_flux"), self.template("image_flux"), self.template("image_sd")]
        self.assertEqual(self.run_jobs(*jobs), [False, False, False])

    def test_image_to_3d_to_mesh_tools_to_texturing_frees_comfyui(self):
        mesh = SimpleNamespace(pipeline_type=["mesh_tools"])
        chat = SimpleNamespace(pipeline_type=["llama"])
        released = self.run_jobs(
            self.template("image_flux"),
            self.template("3d_hunyuan"),
            self.template("3d_hunyuan"),
            chat,  # Not ComfyUI: neither frees nor resets the last workload.
            mesh,
            self.template("3d_ultratex"),
        )
        self.assertEqual(released, [False, True, False, False, True, True])
        self.assertEqual(len(self.releases), 3)


if __name__ == "__main__":
    unittest.main()
