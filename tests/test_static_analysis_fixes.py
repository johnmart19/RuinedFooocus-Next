"""Defects found by Pyright and wider Ruff rules stay fixed."""

import asyncio
import base64
import inspect
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def source(path):
    return (ROOT / path).read_text(encoding="utf-8")


class HardwareTests(unittest.TestCase):
    def test_the_vulkan_row_asks_for_the_vulkan_engine(self):
        from ruinedfooocus.backends.sdcpp import activation

        backend = inspect.signature(activation.status).parameters["backend"]
        self.assertIs(backend.default, inspect.Parameter.empty)
        hardware = source("ruinedfooocus/ui/ui_hardware.py")
        self.assertIn('optional.activation.status("vulkan")', hardware)
        self.assertNotIn("optional.activation.status()", hardware)

    def test_a_setting_that_cannot_be_saved_is_reported(self):
        hardware = source("ruinedfooocus/ui/ui_hardware.py")
        save = hardware[hardware.index("    def save_auto_update(enabled):") :]
        save = save[: save.index("auto_update_toggle.change(")]
        self.assertIn("gr.Warning(", save)
        self.assertNotIn("pass", save)


class ApiTests(unittest.TestCase):
    def test_base64_results_are_read_off_the_event_loop(self):
        from ruinedfooocus.integrations.openai_api import _encoded_file

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.png"
            path.write_bytes(b"\x89PNG data")
            encoded = asyncio.run(asyncio.to_thread(_encoded_file, path))
        self.assertEqual(base64.b64decode(encoded), b"\x89PNG data")
        api = source("ruinedfooocus/integrations/openai_api.py")
        generate = api[api.index("    async def generate(body, request") :]
        generate = generate[: generate.index("\n    @", 1)]
        self.assertNotIn(".read_bytes()", generate)
        self.assertEqual(generate.count("await asyncio.to_thread(_encoded_file, path)"), 2)


class ReportedFailureTests(unittest.TestCase):
    def test_failures_that_were_hidden_are_reported(self):
        worker = source("ruinedfooocus/app/async_worker.py")
        self.assertIn('raise RuntimeError("No generation pipeline was selected.")', worker)
        self.assertNotIn('print("ERROR: No pipeline")', worker)
        library = worker[worker.index('shared.shared_cache["browser"].add_image(') :]
        self.assertIn("except Exception as error:", library[:400])
        self.assertIn("to the Library", library[:600])
        sync = source("ruinedfooocus/core/download_sync.py")
        record = sync[sync.index("record_prepared_native_source(installed") :]
        self.assertIn("Could not record the verified source", record[:400])

    def test_missing_revisions_and_branches_are_named(self):
        launch = source("ruinedfooocus/packaging/launch_util.py")
        self.assertIn("is not available from origin.", launch)
        hashbang = source("ruinedfooocus/features/automation/hashbang_pipeline.py")
        self.assertIn("if remote_branch is None:", hashbang)
        editing = source("ruinedfooocus/features/gallery/editing_workflow.py")
        self.assertIn("ValueError, AttributeError) as error:", editing)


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


if __name__ == "__main__":
    unittest.main()
