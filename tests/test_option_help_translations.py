"""Every description RF gives a template option is in the UI catalogue, in every locale."""

import json
import unittest
from pathlib import Path

from ruinedfooocus.features.generation.comfy_templates import OPTION_HELP, _described

TRANSLATIONS = Path(__file__).resolve().parents[1] / "ruinedfooocus" / "resources" / "translations"


class OptionHelpTranslationTests(unittest.TestCase):
    def test_each_description_has_a_key_and_a_translation(self):
        legacy = json.loads((TRANSLATIONS / "legacy-keys.json").read_text(encoding="utf-8"))
        missing = sorted(text for text in set(OPTION_HELP.values()) if text not in legacy)
        self.assertEqual(missing, [], "Add these to the catalogue (check_translations --extract)")
        for path in sorted(TRANSLATIONS.glob("*.json")):
            if path.stem in ("legacy-keys", "manifest", "en"):
                continue
            catalogue = json.loads(path.read_text(encoding="utf-8"))
            untranslated = [
                text
                for text in set(OPTION_HELP.values())
                if catalogue.get(legacy[text]) in (None, text)
            ]
            self.assertEqual(untranslated, [], path.stem)

    def test_a_renamed_or_numbered_option_keeps_its_description(self):
        for label, name in (
            ("Grow the mask", "mask expand"),
            ("Line width", "stick width"),
            ("Resize the picture to fit", "auto resize input"),
            ("Control: strength 1/2", "strength"),
            ("Noise schedule: shift 2/2", "shift"),
        ):
            (option,) = _described([{"label": label}])
            self.assertEqual(option.get("info"), OPTION_HELP[name], label)


if __name__ == "__main__":
    unittest.main()
