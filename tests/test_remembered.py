"""Startup answers are kept between starts and forgotten when what they rest on changes."""

import tempfile
import unittest
from pathlib import Path

from ruinedfooocus.core import remembered


class RememberedTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source = self.folder / "templates.json"
        self.source.write_text("1")
        self.calls = []

        @remembered.remembered("test")
        def answer(name, number=0):
            self.calls.append(name)
            if name == "not ready":
                raise RuntimeError("ComfyUI is not loaded")
            return None if name == "nothing" else {"name": name, "number": number}

        self.answer = answer
        self.addCleanup(self.switch_off)

    def switch_off(self):
        timer = remembered._state["timer"]
        if timer is not None:
            timer.cancel()
        remembered._state.update(file=None, stamp=None, answers={}, timer=None)

    def start(self):
        """RF starts (again)."""
        remembered.save()
        self.switch_off()
        return remembered.activate(self.folder, [self.source])

    def test_without_the_server_every_call_is_worked_out(self):
        self.answer("a")
        self.answer("a")
        self.assertEqual(self.calls, ["a", "a"])

    def test_answers_survive_a_start_also_when_they_are_none(self):
        self.start()
        first = self.answer("a", 3), self.answer("nothing")
        self.start()
        self.assertEqual((self.answer("a", 3), self.answer("nothing")), first)
        self.assertEqual(self.calls, ["a", "nothing"])
        self.answer("a", 4)
        self.assertEqual(len(self.calls), 3)

    def test_a_changed_source_forgets_them(self):
        self.assertFalse(self.start())
        self.answer("a")
        self.assertTrue(self.start())
        self.source.write_text("changed")
        self.assertFalse(self.start())
        self.answer("a")
        self.assertEqual(self.calls, ["a", "a"])

    def test_the_code_behind_every_answer_is_a_source(self):
        # An answer worked out by changed code must not come from the last start.
        package = Path(remembered.__file__).resolve().parents[1]
        sources = {Path(file) for file in remembered.sources()}
        for file in package.rglob("*.py"):
            if "\n@remembered(" in file.read_text(encoding="utf-8"):
                self.assertIn(file, sources)
        comfy = package.parent / "repositories" / "ComfyUI"
        for name in ("comfy/samplers.py", "comfy_extras/nodes_resolution.py"):
            if (comfy / name).is_file():
                self.assertIn(comfy / name, sources)

    def test_a_failure_is_not_kept(self):
        self.start()
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                self.answer("not ready")
        self.assertEqual(len(self.calls), 2)

    def test_a_damaged_file_is_only_a_slow_start(self):
        (self.folder / "startup-answers.json").write_text("{broken")
        self.start()
        self.assertEqual(self.answer("a")["name"], "a")


if __name__ == "__main__":
    unittest.main()
