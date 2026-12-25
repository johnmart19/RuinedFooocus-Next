"""One Button for every image, saved One Button presets and automatic LoRA trigger words."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.features.prompting import prompt_processing
from ruinedfooocus.features.prompting.one_button import random_prompt
from ruinedfooocus.features.prompting.one_button.one_button_presets import OneButtonPresets


class RandomPromptTests(unittest.TestCase):
    def test_every_image_gets_a_new_prompt_in_place_of_the_typed_one(self):
        data = {"random_prompt": {"preset": "Standard"}, "base_model_name": "model.safetensors"}
        with patch.object(random_prompt, "random_prompt", side_effect=["a red fox", "an old ship"]):
            texts = [prompt_processing.process_prompt([], "typed", "", data)[0] for _ in range(2)]
        self.assertEqual(texts, ["a red fox", "an old ship"])

    def test_a_typed_prompt_stays_without_it(self):
        self.assertEqual(prompt_processing.process_prompt([], "typed", "", {})[0], "typed")
        self.assertEqual(
            prompt_processing.process_prompt([], "", "", {"random_prompt": None})[0], ""
        )


class OwnPresetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patcher = patch.object(OneButtonPresets, "OBP_FILE", Path(folder.name) / "obp_presets.json")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_saved_preset_keeps_the_changed_options_and_can_be_deleted(self):
        values = random_prompt.preset_values({"preset": "Standard", "insanity_level": 9})
        OneButtonPresets().save("  My   mix ", values)
        presets = OneButtonPresets()
        self.assertEqual(presets.own_names(), ["My mix"])
        self.assertEqual(presets.get_obp_preset("My mix")["insanitylevel"], 9)
        self.assertNotEqual(presets.get_obp_preset("Standard")["insanitylevel"], 9)
        # The generator knows a preset that was saved after it was loaded.
        with patch("builtins.print") as said:
            random_prompt.random_prompt({"preset": "My mix", "prompt_enhance": "none"})
        self.assertNotIn("not found", str(said.call_args_list))
        self.assertTrue(presets.delete("My mix"))
        self.assertEqual(OneButtonPresets().own_names(), [])

    def test_a_damaged_file_is_kept_and_not_written_over(self):
        file = OneButtonPresets.OBP_FILE
        file.write_text('{"mine": {"subject": "fox"}, ', encoding="utf-8")
        OneButtonPresets().save("second", {"subject": "owl"})
        (kept,) = file.parent.glob("obp_presets.json.damaged-*")
        self.assertIn('"mine"', kept.read_text(encoding="utf-8"))
        self.assertEqual(OneButtonPresets().own_names(), ["second"])

    def test_one_unusable_entry_does_not_lose_the_other_presets(self):
        file = OneButtonPresets.OBP_FILE
        file.write_text(json.dumps({"mine": {"subject": "fox"}, "note": "by hand"}), "utf-8")
        OneButtonPresets().save("second", {"subject": "owl"})
        self.assertEqual(sorted(OneButtonPresets().own_names()), ["mine", "second"])
        self.assertEqual(json.loads(file.read_text("utf-8"))["note"], "by hand")

    def test_a_file_that_cannot_be_read_is_not_written_over(self):
        file = OneButtonPresets.OBP_FILE
        file.write_text("{}", "utf-8")
        target = "ruinedfooocus.features.prompting.one_button.one_button_presets.load_json"
        with patch(target, side_effect=PermissionError("in use")):
            presets = OneButtonPresets()
        self.assertIn("Standard", presets.opb_presets)
        with self.assertRaises(PermissionError):
            presets.save("mine", {"subject": "fox"})
        self.assertEqual(file.read_text("utf-8"), "{}")

    def test_a_save_writes_only_presets_that_differ_from_the_bundled_ones(self):
        file = OneButtonPresets.OBP_FILE
        changed = OneButtonPresets().get_obp_preset("Standard") | {"insanitylevel": 9}
        file.write_text(json.dumps({"Standard": changed}), "utf-8")
        OneButtonPresets().save("mine", {"subject": "fox"})
        self.assertEqual(sorted(json.loads(file.read_text("utf-8"))), ["Standard", "mine"])
        self.assertEqual(OneButtonPresets().get_obp_preset("Standard")["insanitylevel"], 9)

    def test_built_in_presets_are_protected(self):
        for name in ("Standard", "", "Custom...", "a/b"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                OneButtonPresets().save(name, {})
        self.assertFalse(OneButtonPresets().delete("Standard"))


class TriggerWordTests(unittest.TestCase):
    WORDS = {
        "hanfu.sft": ["hanfu", "hanfu, long sleeves"],
        "duo.sft": ["ab3x, solo"],
        "none.sft": [],
    }

    def run_prompt(self, prompt, loras, styles=("LoRA keywords",)):
        models = SimpleNamespace(
            get_names=lambda kind: list(self.WORDS),
            get_file=lambda kind, name: Path(name),
            get_models_by_path=lambda kind, path, fetch: {"trainedWords": self.WORDS[path.name]},
        )
        data = {"loras": [[name, f"0.8 - {name}"] for name in loras]}
        with patch("ruinedfooocus.app.state.models", models, create=True):
            return prompt_processing.process_prompt(list(styles), prompt, "", data)[0]

    def test_the_main_words_go_in_front_once(self):
        self.assertEqual(self.run_prompt("1girl, solo", ["hanfu.sft"]), "hanfu, 1girl, solo")
        self.assertEqual(self.run_prompt("1girl, Hanfu", ["hanfu.sft"]), "1girl, Hanfu")
        self.assertEqual(
            self.run_prompt("1girl, solo", ["duo.sft", "hanfu.sft"]), "ab3x, hanfu, 1girl, solo"
        )

    def test_a_lora_without_words_or_without_the_choice_changes_nothing(self):
        self.assertEqual(self.run_prompt("1girl", ["none.sft"]), "1girl")
        self.assertEqual(self.run_prompt("1girl", []), "1girl")
        self.assertEqual(self.run_prompt("1girl", ["hanfu.sft"], styles=()), "1girl")

    def test_a_typed_lora_counts_and_its_own_name_does_not(self):
        text = self.run_prompt("1girl <lora:hanfu:0.7>", [])
        self.assertTrue(text.startswith("hanfu, 1girl"), text)


if __name__ == "__main__":
    unittest.main()
