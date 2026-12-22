"""ONNX models use the graphics card only with room to spare, and never fail because of it."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.app import resource_monitor
from ruinedfooocus.features.image_processing import auxiliary_resources, onnx_session
from ruinedfooocus.packaging import backend_preferences

GB = 1024**3


class Session:
    fails = False

    def __init__(self, path, sess_options=None, providers=None):
        self.gpu = sess_options is not None

    def get_outputs(self):
        return [SimpleNamespace(name="other"), SimpleNamespace(name="last")]

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, names, feed):
        if self.gpu and Session.fails:
            raise RuntimeError("device lost")
        return [("gpu" if self.gpu else "cpu", names[0], feed["input"])]


class OnnxSessionTests(unittest.TestCase):
    def setUp(self):
        Session.fails = False
        options = SimpleNamespace(add_provider_for_devices=lambda *_: None)
        runtime = SimpleNamespace(InferenceSession=Session, SessionOptions=lambda: options)
        for patcher in (
            patch.dict(sys.modules, {"onnxruntime": runtime}),
            patch.object(onnx_session, "_gpu_device", return_value=object()),
            patch.object(backend_preferences, "force_cpu_for_auxiliary", return_value=False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.model = onnx_session.OnnxModel("tagger.onnx", GB)

    def run_with(self, free_gb):
        vram = {"free": free_gb * GB, "total": 24 * GB, "shared": False}
        with patch.object(resource_monitor, "sample", return_value={"vram": vram}):
            return self.model.run("prediction", 1)

    def test_the_card_is_used_with_room_and_freed_for_the_next_job(self):
        self.assertEqual(self.run_with(8), ("gpu", "last", 1))
        auxiliary_resources.release_except()
        self.assertIsNone(self.model.session)

    def test_a_full_card_means_the_cpu_and_that_session_stays(self):
        self.assertEqual(self.run_with(3.5)[0], "cpu")
        auxiliary_resources.release_except()
        self.assertIsNotNone(self.model.session)

    def test_use_cpu_for_everything_is_respected(self):
        with patch.object(backend_preferences, "force_cpu_for_auxiliary", return_value=True):
            self.assertEqual(self.run_with(20)[0], "cpu")

    def test_a_failure_on_the_card_is_answered_by_the_cpu(self):
        Session.fails = True
        self.assertEqual(self.run_with(8)[0], "cpu")
        self.assertFalse(self.model.on_gpu)


if __name__ == "__main__":
    unittest.main()
