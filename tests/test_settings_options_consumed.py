"""Every option the Settings page saves is read by the application.

An option nobody reads promises behaviour the app does not have. This is a source
check: it does not build the page or load a model.
"""

from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
EDITORS = (
    "ruinedfooocus/ui/ui_settings.py",
    "ruinedfooocus/core/settings_schema.py",
    "ruinedfooocus/core/settings_validation.py",
)


class SettingsOptionsConsumedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = (ROOT / EDITORS[0]).read_text(encoding="utf-8")
        cls.readers = {
            path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
            for path in (ROOT / "ruinedfooocus").rglob("*.py")
            if path.relative_to(ROOT).as_posix() not in EDITORS
        }

    def read_by_application(self, key):
        quoted = re.compile("[\"']" + re.escape(key) + "[\"']")
        if any(quoted.search(text) for text in self.readers.values()):
            return True
        # startup_<option> is read as "startup_" + option from the launch arguments.
        prefix, _, option = key.partition("_")
        composed = re.compile("[\"']" + prefix + "_[\"']\\s*\\+")
        return bool(option) and any(
            composed.search(text) and re.search("[\"']" + re.escape(option) + "[\"']", text)
            for text in self.readers.values()
        )

    def test_each_saved_settings_field_has_a_reader(self):
        keys = sorted(set(re.findall(r'add_setting\(\s*"([a-z0-9_]+)"', self.page)))
        self.assertGreater(len(keys), 30)
        unread = [
            key
            for key in keys
            # A trailing "__" is a prefix completed with a name at run time.
            if not key.endswith("__") and not self.read_by_application(key)
        ]
        self.assertEqual(unread, [])

    def test_prefixed_sampling_fields_are_read_by_their_prefix(self):
        self.assertIn('add_setting("llm_sampling__" + name', self.page)
        # Validation folds the prefixed fields into the saved "llm_sampling" mapping.
        validation = (ROOT / EDITORS[2]).read_text(encoding="utf-8")
        self.assertIn('key.startswith("llm_sampling__")', validation)
        self.assertTrue(any('"llm_sampling"' in text for text in self.readers.values()))

    def test_progress_polling_uses_the_saved_update_interval(self):
        app = self.readers["ruinedfooocus/ui/app.py"]
        # The loop that publishes previews and progress waits between worker results.
        loop = app[app.index("flag, product = worker.task_result(task_id)") :]
        loop = loop[: loop.index("finally:")]
        self.assertRegex(loop, 'default_settings.get."update_interval", 0.1.')
        self.assertIn("time.sleep(", loop)
        self.assertNotIn("time.sleep(0.1)", loop)

    def test_the_page_offers_no_metadata_switch_the_library_cannot_honour(self):
        # Saved images always carry their recipe: the Library and Editor read it back.
        self.assertNotIn("save_metadata", self.page)
        self.assertNotIn("save_metadata", (ROOT / EDITORS[1]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
