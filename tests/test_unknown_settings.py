"""Saving settings refuses names that are none, and accepts every one the pages use."""

import re
import unittest
from pathlib import Path

from ruinedfooocus.core.settings_validation import refuse_unknown

SOURCE = Path(__file__).resolve().parents[1] / "frontend" / "src"
READ = re.compile(r"(?:vals|values|defaults|defs)\??\.([a-z]+_[a-z0-9_]+)")
WRITTEN = re.compile(r"(?:save|update\w*)\(\{ ?([a-z]+_[a-z0-9_]+)")
SAVED = re.compile(r"^\s+([a-z_]+): draft\.", re.M)  # "Save as defaults" of the Images page


class UnknownSettingTests(unittest.TestCase):
    def test_a_name_that_is_no_setting_is_refused_with_a_hint(self):
        with self.assertRaisesRegex(ValueError, "'bogus_key'"):
            refuse_unknown({"bogus_key": 1}, {})
        with self.assertRaisesRegex(ValueError, "did you mean 'sampler_name'"):
            refuse_unknown({"sampler_nam": "euler"}, {})

    def test_settings_already_saved_and_those_of_the_pages_are_accepted(self):
        refuse_unknown({"older_setting": 1}, {"older_setting": 0})
        names = {
            name
            for path in SOURCE.rglob("*.ts*")
            for name in READ.findall(path.read_text(encoding="utf-8"))
        }
        for path in (SOURCE / "components" / "settings").glob("*.tsx"):
            names |= set(WRITTEN.findall(path.read_text(encoding="utf-8")))
        panel = SOURCE / "components" / "workspace" / "ImageInspector.tsx"
        names |= set(
            SAVED.findall(
                panel.read_text(encoding="utf-8")
                .split("generation/defaults", 1)[1]
                .split("flatMap")[0]
            )
        )
        self.assertGreater(len(names), 10)
        refuse_unknown(names, {})


if __name__ == "__main__":
    unittest.main()
