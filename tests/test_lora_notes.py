"""What RF reads from a LoRA maker's page and pictures."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.features.models import lora_notes

PAGE = """<p>A bartender from a game.</p><p>Recommended base prompt:</p>
<pre>best quality, 1girl, ab3x, pink hair</pre><p>Outfit1 (bartender):</p>
<pre>grey shirt, black jacket, white gloves</pre><p>Tips: the tail is optional.</p>
<p>resolution: 832x1216 / strength: 1.0</p><h3>Illustrious Version:</h3>
<p>steps: 30 / strength: 0.8</p>"""
LOOKS = ["pink hair", "horns", "grey shirt", "black jacket", "white gloves"]


def examples(*prompts):
    return {"images": [{"meta": {"prompt": prompt}} for prompt in prompts]}


class LookTests(unittest.TestCase):
    def test_what_the_pictures_share_is_the_character_and_not_the_scene(self):
        shared = (
            "ab3x, (pink hair:1.2), horns, grey shirt, black jacket, white gloves, half-closed eyes"
        )
        data = examples(
            *(
                f"best quality, {shared}, bar \\\\(place\\\\), {x}"
                for x in ("sofa", "red hat", "cup")
            )
        )
        self.assertEqual(lora_notes.looks(data), LOOKS)

    def test_a_style_or_too_few_pictures_give_nothing(self):
        self.assertEqual(
            lora_notes.looks(examples(*["long hair, glowing hair, neon hair"] * 5)), []
        )
        self.assertEqual(lora_notes.looks(examples(", ".join(LOOKS), ", ".join(LOOKS))), [])
        self.assertEqual(lora_notes.looks(None), [])
        self.assertEqual(lora_notes.looks({"images": [None, {"meta": None}, {"meta": {}}]}), [])

    def test_the_prompts_own_words_win(self):
        add = lora_notes.missing_looks
        self.assertEqual(add("1girl, library", LOOKS), LOOKS)
        self.assertEqual(add("a girl in a red dress", LOOKS), ["pink hair", "horns"])
        self.assertNotIn("pink hair", add("1girl, blonde hair", LOOKS))


class PageTests(unittest.TestCase):
    VERSIONS = ("Anima", "Illustrious")

    def test_each_version_reads_its_own_part(self):
        text = lora_notes.page_text(PAGE)
        own = [lora_notes.own_section(text, v, self.VERSIONS) for v in self.VERSIONS]
        self.assertEqual([lora_notes.strength(part) for part in own], [1.0, 0.8])
        self.assertIsNone(lora_notes.strength(text))
        self.assertEqual(
            [item["label"] for item in lora_notes.outfits(own[0])],
            ["Recommended base prompt", "Outfit1 (bartender)"],
        )

    def test_ranges_and_nonsense(self):
        self.assertEqual(lora_notes.strength("Weight: 0.6-0.8"), 0.7)
        self.assertIsNone(lora_notes.strength("weight 9, strength 0"))
        self.assertEqual(
            lora_notes.outfits(
                "I love this outfit, really, a lot of it, honestly, thanks for all your nice words"
            ),
            [],
        )

    def test_the_page_is_read_once_and_never_offline(self):
        with tempfile.TemporaryDirectory() as folder:
            lora = Path(folder) / "x.safetensors"
            lora.write_bytes(b"x")
            models = SimpleNamespace(
                offline=True,
                get_file=lambda kind, name: lora,
                get_models_by_path=lambda kind, path, fetch: {"modelId": 7, "name": "Anima"},
            )
            reply = {
                "description": PAGE,
                "versions": [],
                "modelVersions": [{"name": "Illustrious"}],
            }
            with (
                patch(
                    "ruinedfooocus.core.model_cache.model_cache_file",
                    return_value=Path(folder) / "x",
                ),
                patch(
                    "ruinedfooocus.features.models.model_sources.civitai_metadata",
                    return_value=reply,
                ) as read,
            ):
                self.assertIsNone(lora_notes.notes(models, "x")["strength"])
                read.assert_not_called()
                models.offline = False
                for _ in range(2):
                    self.assertEqual(lora_notes.notes(models, "x")["strength"], 1.0)
                read.assert_called_once()
            self.assertEqual(json.loads((Path(folder) / "x.page.json").read_text("utf-8"))["id"], 7)


if __name__ == "__main__":
    unittest.main()
