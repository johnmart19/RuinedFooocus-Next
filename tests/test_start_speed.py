"""What keeps a start fast: nothing is worked out or loaded again that has not changed."""

import subprocess
import sys
import tempfile
import unittest
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from ruinedfooocus.backends.comfy import compiler_later, workflow_templates as wt
from ruinedfooocus.core import remembered
from ruinedfooocus.features.generation import comfy_templates as ct


class KeptAnswersTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.addCleanup(self.stop)
        remembered.activate(self.folder, [Path(__file__)])

    def stop(self):
        if remembered._state["timer"] is not None:
            remembered._state["timer"].cancel()
        remembered._state.update(file=None, stamp=None, answers={}, timer=None)

    def restart(self):
        remembered.save()
        self.stop()
        remembered.activate(self.folder, [Path(__file__)])
        for name in ("template_kind", "image_loaders"):
            getattr(ct, name).cache_clear()

    def test_a_workflow_that_only_writes_text_is_converted_once(self):
        with patch.object(ct, "workflow", side_effect=wt.TemplateError("only text")) as convert:
            for _ in range(2):
                with self.assertRaisesRegex(wt.TemplateError, "only text"):
                    ct.template_kind("rf_test_text_only")
                self.assertEqual(ct.option_names("rf_test_text_only"), [])
                self.assertIsNone(ct.template_canvas("rf_test_text_only"))
                self.assertEqual(ct.image_loaders("rf_test_text_only"), ())
                first = convert.call_count
                self.restart()
        self.assertEqual(convert.call_count, first)

    def test_options_are_kept_unless_they_name_this_pcs_processors(self):
        plain = [{"name": "device", "choices": ["auto", "gpu", "cpu"]}]
        cards = [{"name": "device", "choices": ["cpu", "gpu:0"]}]
        for name, found, reads in (("plain", plain, 1), ("cards", cards, 3)):
            with patch.object(ct, "_options", return_value=found) as read:
                for _ in range(2):
                    self.assertEqual(ct.options(f"rf_test_{name}"), found)
                    self.restart()
            # Live: once to see that they may not be kept, then at every call.
            self.assertEqual(read.call_count, reads)

    def test_changing_the_options_handed_out_does_not_change_the_kept_ones(self):
        with patch.object(ct, "_options", return_value=[{"name": "a", "default": 1}]):
            ct.options("rf_test_copy")[0]["default"] = 2
            self.assertEqual(ct.options("rf_test_copy")[0]["default"], 1)

    def test_what_create_waits_for_does_not_convert_the_workflow_again(self):
        flow = wt.Workflow(
            prompt={"1": {"class_type": "BasicGuider", "inputs": {}}}, controls=[], outputs=[]
        )
        asked = (ct._run_facts, ct._workflow_size, ct._mask_inputs, ct._shape)
        with (
            patch.object(ct, "workflow", return_value=flow) as convert,
            patch.object(ct, "sampling_used", return_value={"steps": 4}),
        ):
            first = [ask("rf_test_facts") for ask in asked]
            converted = convert.call_count
            self.restart()
            self.assertEqual([ask("rf_test_facts") for ask in asked], first)
        self.assertEqual(convert.call_count, converted)
        self.assertEqual(first[0], {"roles": [], "sampling": {"steps": 4}, "without_cfg": True})

    def test_a_missing_comfyui_is_asked_again(self):
        with patch.object(ct, "workflow", side_effect=ImportError("nodes")) as convert:
            for _ in range(2):
                with self.assertRaises(ImportError):
                    ct.template_kind("rf_test_not_ready")
                self.restart()
        self.assertEqual(convert.call_count, 2)

    def test_an_unknown_model_is_kept_only_once_comfyui_has_looked_at_it(self):
        import ruinedfooocus.app.state  # noqa: F401  (loads the model handler in its order)
        from ruinedfooocus.features.models import model_handler

        models, architecture = model_handler.Models, "ruinedfooocus.features.models"
        for ready, header, looks in ((True, {"a": {}}, 1), (False, {"a": {}}, 2), (True, {}, 2)):
            with (
                self.subTest(ready=ready, header=header),
                patch.object(models, "_detect_checkpoint_base", return_value=None) as detect,
                patch.object(models, "read_safetensors_header", return_value=header),
                patch(
                    f"{architecture}.model_architecture.native_detector_ready", return_value=ready
                ),
            ):
                for _ in range(2):
                    signature = (1, 2, f"{ready}{len(header)}.safetensors")
                    self.assertIsNone(models._remembered_base(*signature))
                self.assertEqual(detect.call_count, looks)


class LockedPackagesTests(unittest.TestCase):
    def test_pip_runs_only_when_a_locked_version_is_missing(self):
        from ruinedfooocus.packaging import bootstrap_lock

        with tempfile.TemporaryDirectory() as folder:
            lock = Path(folder) / "requirements_versions.txt"
            line = 'packaging=={}; python_version >= "3" \\\n    --hash=sha256:0\n'
            for wanted, there in ((version("packaging"), True), ("0.1", False)):
                lock.write_text("# lock\n--require-hashes\n" + line.format(wanted))
                self.assertEqual(bootstrap_lock.already_installed(folder), there)
            with patch.object(bootstrap_lock.subprocess, "run") as run:
                run.return_value.returncode = 0
                bootstrap_lock.install_bootstrap(folder)
                self.assertTrue(run.called)
            lock.write_text(line.format(version("packaging")))
            with patch.object(bootstrap_lock.subprocess, "run") as run:
                run.return_value.returncode = 0
                bootstrap_lock.install_bootstrap(folder)
                self.assertFalse(run.called)
                bootstrap_lock.install_bootstrap(folder, force=True)
                self.assertTrue(run.called)


class CompilerLaterTests(unittest.TestCase):
    def run_python(self, code):
        # A process of its own: another test may have loaded the compiler already.
        root = Path(compiler_later.__file__).resolve().parents[3]
        done = subprocess.run(
            [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=300
        )
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])

    def test_torchvision_loads_without_the_compiler_and_it_still_works_later(self):
        self.run_python(
            "import sys\n"
            "from ruinedfooocus.backends.comfy.compiler_later import compiler_later\n"
            "with compiler_later():\n"
            "    import torch, torch._dynamo, torchvision\n"
            "    @torch._dynamo.disable\n"
            "    def marked(x): return x\n"
            "assert 'torch._dynamo' not in sys.modules\n"
            "assert '_dynamo' not in vars(torch)\n"
            "assert marked._torchdynamo_disable and marked(3) == 3\n"
            "boxes = torch.tensor([[0., 0., 2., 2.]])\n"
            "torchvision.ops.roi_align(torch.ones(1, 1, 4, 4), [boxes], 2)\n"
            "import torch._dynamo.eval_frame\n"
            "assert torch._dynamo.disable.__module__.startswith('torch._dynamo')\n"
        )

    def test_whoever_needs_the_compiler_meanwhile_gets_it(self):
        self.run_python(
            "from ruinedfooocus.backends.comfy.compiler_later import compiler_later\n"
            "with compiler_later():\n"
            "    import torch, torch._dynamo\n"
            "    from torch._dynamo.eval_frame import is_dynamo_supported\n"
            "    assert torch._dynamo.reset\n"
        )


if __name__ == "__main__":
    unittest.main()
