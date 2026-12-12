"""Defects found by Pyright and wider Ruff rules stay fixed."""

import base64
import inspect
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def source(path):
    return (ROOT / path).read_text(encoding="utf-8")


class HardwareTests(unittest.TestCase):
    def test_the_vulkan_status_needs_its_backend(self):
        from ruinedfooocus.backends.sdcpp import activation

        # The hardware page passes "vulkan" (checked in test_settings_ui); a call
        # without it fails instead of describing some other build.
        backend = inspect.signature(activation.status).parameters["backend"]
        self.assertIs(backend.default, inspect.Parameter.empty)

    def test_a_setting_that_cannot_be_saved_is_reported(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from ui_test_helpers import function_from

        gr = SimpleNamespace(Warning=Mock(), Request=object)
        save = function_from(
            "ruinedfooocus/ui/ui_hardware.py",
            "save_channel",
            {
                "gr": gr,
                "locale_of": lambda request: "en",
                "localize": lambda text, locale, **values: text,
                "native_sources_status": lambda locale=None: "",
            },
        )
        stored = SimpleNamespace(
            default_settings={}, save_settings=Mock(side_effect=OSError("disk full"))
        )
        import ruinedfooocus.app as app_package

        def live(settings):
            module = SimpleNamespace(settings=settings)
            return (
                patch.dict(sys.modules, {"ruinedfooocus.app.state": module}),
                patch.object(app_package, "state", module, create=True),
            )

        first, second = live(stored)
        with first, second:
            save("latest", None)
        self.assertEqual(stored.default_settings["native_update_channel"], "latest")
        self.assertIn("disk full", gr.Warning.call_args.args[0])
        stored.save_settings = Mock()
        gr.Warning.reset_mock()
        first, second = live(stored)
        with first, second:
            save("pinned", None)
        stored.save_settings.assert_called_once()
        gr.Warning.assert_not_called()


class ApiTests(unittest.TestCase):
    def test_base64_results_are_returned_exactly(self):
        from unittest.mock import Mock, patch

        import test_api_chat_corrections as api_fixture
        from test_api_live_contracts import job

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.png"
            path.write_bytes(b"\x89PNG data")
            harness = api_fixture.ApiErrorTests(methodName="run")
            client, _ = harness.client(Mock(return_value=job(("result", [str(path)]))))
            self.addCleanup(harness.doCleanups)
            reads = []
            read_bytes = Path.read_bytes

            def recorded(file):
                if file.name == path.name:
                    import asyncio

                    try:
                        asyncio.get_running_loop()
                        reads.append("on the event loop")
                    except RuntimeError:
                        reads.append("off the loop")
                return read_bytes(file)

            with patch.object(Path, "read_bytes", recorded):
                response = client.post(
                    "/images/generations",
                    json={"prompt": "a cat", "response_format": "b64_json"},
                )
            # Encoding a large result on the event loop would stall other requests.
            self.assertEqual(reads, ["off the loop"])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(base64.b64decode(response.json()["data"][0]["b64_json"]), b"\x89PNG data")


class ReportedFailureTests(unittest.TestCase):
    def test_a_recording_failure_keeps_the_download_and_says_why(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        from ruinedfooocus.core.download_sync import notify_artifact_published

        with tempfile.TemporaryDirectory() as folder:
            installed = Path(folder) / "model.safetensors"
            installed.write_bytes(b"weights")
            state = SimpleNamespace(
                path_manager=SimpleNamespace(model_paths={"cache_path": Path(folder) / "cache"}),
                models=None,
            )
            with (
                patch.dict(sys.modules, {"ruinedfooocus.app.state": state}),
                patch(
                    "ruinedfooocus.features.models.model_identity.record_prepared_native_source",
                    side_effect=OSError("cache is read-only"),
                ),
                patch("builtins.print") as printed,
            ):
                notify_artifact_published(installed, object(), {"size": 7})
            self.assertTrue(installed.is_file())
        self.assertIn(
            "Could not record the verified source of model.safetensors", str(printed.mock_calls)
        )

    def test_a_broken_color_profile_is_named(self):
        from PIL import Image

        from ruinedfooocus.features.gallery.editing_workflow import working_image

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profiled.png"
            Image.new("RGBA", (4, 4), (200, 10, 10, 255)).save(path, icc_profile=b"not a profile")
            with self.assertRaisesRegex(
                ValueError, "embedded color profile could not be converted"
            ):
                working_image(path)


class LiveSettingsTests(unittest.TestCase):
    def test_handlers_read_the_live_settings_not_the_startup_copy(self):
        import ast

        tree = ast.parse(source("ruinedfooocus/ui/app.py"))
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

        def in_function(node):
            while node in parents:
                node = parents[node]
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    return True
            return False

        names = [node for node in ast.walk(tree) if isinstance(node, ast.Name)]
        # The settings manager reloads and replaces its dictionary; a module-level
        # copy would keep the values from startup.
        self.assertFalse([n.lineno for n in names if n.id == "ui_defaults" and in_function(n)])
        self.assertFalse([n.lineno for n in names if n.id == "settings"])
        self.assertTrue(any(n.id == "settings_manager" and in_function(n) for n in names))


class SecondPassTests(unittest.TestCase):
    def test_output_size_accepts_pil_images_and_arrays(self):
        import numpy as np
        from PIL import Image
        from ui_test_helpers import function_from

        size = function_from("ruinedfooocus/app/async_worker.py", "_pixel_size", {"Image": Image})
        self.assertEqual(size(Image.new("RGB", (7, 5))), (7, 5))
        self.assertEqual(size(np.zeros((5, 7, 3), dtype=np.uint8)), (7, 5))

    def test_a_saved_lora_without_a_caption_is_named(self):
        from ruinedfooocus.features.generation.defaults import generation_defaults

        with self.assertRaisesRegex(ValueError, "weight - name"):
            generation_defaults({"loras": [{"caption": None}]})

    def test_only_a_reset_from_a_closed_client_is_dropped_from_the_log(self):
        import logging
        import sys

        from ruinedfooocus.packaging.launch_util import _not_closed_by_peer

        def record(message, error):
            try:
                raise error
            except Exception:
                return logging.LogRecord("asyncio", 40, "", 0, message, (), sys.exc_info())

        lost = "Exception in callback _ProactorBasePipeTransport._call_connection_lost(None)"
        self.assertFalse(_not_closed_by_peer(record(lost, ConnectionResetError(10054, "x"))))
        self.assertTrue(_not_closed_by_peer(record(lost, ValueError("x"))))
        self.assertTrue(_not_closed_by_peer(record("other", ConnectionResetError(10054, "x"))))
        self.assertIn(_not_closed_by_peer, logging.getLogger("asyncio").filters)


if __name__ == "__main__":
    unittest.main()
