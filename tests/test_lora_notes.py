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


class AutomaticWordTests(unittest.TestCase):
    COMPLETE = [
        "ex1mp, brown hair, white beret, yellow jacket, brown glove, navel",
        "ex2mp, brown hair, side braid, white beret, key necklace, white shirt",
    ]
    SEPARATE = [
        "lena (blue harbour), pink hair, ahoge, blue eyes, mature female, small breasts",
        "lena (default), maid, white apron, black skirt, black sleeves",
        "alf (detective), black cape, white shirt, black shorts, panties peek",
    ]

    def add(self, prompt, groups, shared=()):
        return lora_notes.automatic_words(prompt, groups, shared)

    def test_the_first_look_unless_another_one_is_named(self):
        self.assertEqual(self.add("1girl, forest", self.COMPLETE)[0], "ex1mp")
        second = self.add("ex2mp, 1girl", self.COMPLETE)
        self.assertIn("key necklace", second)
        self.assertNotIn("ex1mp", second)
        self.assertNotIn("yellow jacket", second)

    def test_a_bare_trigger_gets_the_makers_outfit(self):
        outfit = "odetta, black hat, strapless dress, black gloves, thigh boots"
        words = lora_notes.automatic_words("1girl, harbour", ["odetta"], (), outfit)
        self.assertEqual(
            words, ["odetta", "black hat", "strapless dress", "black gloves", "thigh boots"]
        )
        for prompt in ("1girl in a red bikini", "odetta, black hat, black gloves, harbour"):
            words = lora_notes.automatic_words(prompt, ["odetta"], (), outfit)
            self.assertNotIn("strapless dress", words)

    def test_other_clothes_replace_the_usual_outfit(self):
        outfit = "odetta, black hat, strapless dress, black gloves, thigh boots"
        look = ["odetta, blonde hair, blue eyes, black hat, strapless dress, black gloves"]
        for prompt in ("1girl in a hoodie", "1girl, white underwear, bed", "1girl wearing a cape"):
            for groups in (["odetta"], look):
                words = lora_notes.automatic_words(prompt, groups, (), outfit)
                self.assertEqual(words[0], "odetta")
                self.assertFalse({"black hat", "strapless dress", "black gloves"} & set(words))
        words = lora_notes.automatic_words("1girl, beach", look, (), outfit, own_clothes=True)
        self.assertEqual(words, ["odetta", "blonde hair", "blue eyes"])

    def test_hair_pieces_stay_when_the_clothes_change(self):
        look = (
            "ex1mp, brown hair, black hairband, gold hairclip, hair ribbon, white beret, red shorts"
        )
        words = lora_notes.automatic_words("1girl in a raincoat", [look])
        self.assertEqual(
            words, ["ex1mp", "brown hair", "black hairband", "gold hairclip", "hair ribbon"]
        )
        self.assertEqual(
            lora_notes.replaced_clothes("1girl in a raincoat", [look]),
            ["white beret", "red shorts"],
        )

    def test_looks_described_in_a_sentence(self):
        text = (
            "The trigger lenaharbour carries her \u2014 the long pale blonde hair with blunt "
            "bangs, the feathered bird ears and the blue eyes \u2014 and the kit line puts on her "
            "look: the white dress. Replace the kit line and hair, ears and eyes stay."
        )
        looks = lora_notes.described_looks(text)
        self.assertEqual(
            looks, ["long pale blonde hair", "blunt bangs", "feathered bird ears", "blue eyes"]
        )
        words = lora_notes.automatic_words("1girl in jeans", ["lenaharbour"], looks)
        self.assertEqual(words, ["lenaharbour", *looks])
        self.assertEqual(lora_notes.described_looks("A nice style with blue eyes."), [])

    def test_the_repeated_strength_wins(self):
        page = "Works on site. Weight 1.0 . Illustrious: Weight 1.0 . Remapped (weight 0.5-0.7)"
        self.assertEqual(lora_notes.strength(page), 1.0)
        self.assertIsNone(lora_notes.strength("weight 1.0, or strength 0.6"))

    def test_replaced_clothes_go_into_the_negative_prompt(self):
        outfit = "odetta, blue eyes, black hat, strapless dress, black gloves"
        for prompt, own in (("swimsuit, beach", False), ("beach", True)):
            words = lora_notes.replaced_clothes(prompt, ["odetta"], outfit, own)
            self.assertEqual(words, ["black hat", "strapless dress", "black gloves"])
        words = lora_notes.replaced_clothes("red dress, gloves", ["odetta"], outfit)
        self.assertEqual(words, ["black hat"])
        self.assertEqual(lora_notes.replaced_clothes("harbour", ["odetta"], outfit), [])

    def test_character_and_outfits_in_separate_lists(self):
        words = self.add("1girl, cafe", self.SEPARATE)
        self.assertEqual(words[:2], ["lena \\(blue harbour\\)", "pink hair"])
        self.assertIn("white apron", words)
        self.assertNotIn("small breasts", words)
        chosen = self.add("alf \\(detective\\), 1girl", self.SEPARATE)
        self.assertIn("lena \\(blue harbour\\)", chosen)
        self.assertIn("black cape", chosen)
        self.assertNotIn("white apron", chosen)
        self.assertNotIn("panties peek", chosen)

    def test_clothes_in_the_prompt_leave_only_the_character(self):
        self.assertEqual(self.add("1girl, red dress", self.COMPLETE), ["ex1mp", "brown hair"])
        words = self.add("1girl in a black swimsuit", self.SEPARATE)
        self.assertEqual(words[-1], "mature female")
        self.assertNotIn("maid", words)

    def test_outfit_triggers_that_repeat_the_character(self):
        looks = "ruri, {}, grey hair, twintails, yellow eyes"
        words = self.add(
            "ruri_idol, 1girl", [looks.format("ruri_uniform"), looks.format("ruri_idol")]
        )
        self.assertEqual(words, ["ruri", "grey hair", "twintails", "yellow eyes"])

    def test_nothing_known_adds_nothing(self):
        self.assertEqual(self.add("1girl", []), [])
        self.assertEqual(self.add("", ["hanfu"]), ["hanfu"])


class PresetTests(unittest.TestCase):
    BASE = "mirela, 1girl, white hair, wolf ears, wolf tail"
    HTML = f"""<h2>Mirela :</h2><pre><code>{BASE},</code></pre>
<pre><code>red hat, white shirt, black skirt, geta,</code></pre>
<h3>Optional :</h3><pre><code>holding shield, holding sword,</code></pre>
<h3>Alternative :</h3>
<pre><code>{BASE}, mirela \\(night shift nurse\\), nurse cap, orange dress, white apron</code></pre>
<pre><code>{BASE}, mirela \\(sheriff\\), white shirt, black pants, black boots</code></pre>
<pre><code>steps: 10 / cfg: 1.5</code></pre>"""

    def test_the_lists_of_a_page_become_named_looks(self):
        blocks = lora_notes.tag_blocks(self.HTML)
        found = lora_notes.presets([], blocks)
        self.assertEqual(
            [item["label"] for item in found], ["Mirela", "night shift nurse", "sheriff"]
        )
        self.assertIn("wolf ears", found[0]["words"])
        self.assertIn("red hat", found[0]["words"])
        self.assertEqual(
            lora_notes.extras(blocks, found),
            [{"label": "Optional", "words": "holding shield, holding sword"}],
        )

    def test_an_outfit_brings_the_character_and_a_name_from_the_sentence(self):
        groups = [
            "1ab, white hair, red scarf, black dress, black gloves",
            "2ab, white hair, black coat, black hat, black boots",
        ]
        text = (
            f'Add "{groups[0]}" for Okita (1st Ascension). / Add "{groups[1]}" for her winter look.'
        )
        self.assertEqual(
            [item["label"] for item in lora_notes.presets(groups, [], text)],
            ["Okita (1st Ascension)", "winter look"],
        )
        separate = ["x4m, pink hair, horns", "grey shirt, black jacket, white gloves"]
        self.assertTrue(lora_notes.presets(separate, [])[0]["words"].startswith("x4m, pink hair"))

    def test_own_clothes_keep_everything_that_is_the_character(self):
        groups = [
            "1ab, red hair, two side up, sidelocks, forehead mark, sharp fingernails, long coat, "
            "red scarf, black boots, belt"
        ]
        shared = ["very long hair", "hair bow", "belt"]
        words = lora_notes.automatic_words("1girl, beach", groups, shared, own_clothes=True)
        self.assertEqual(
            words,
            [
                "1ab",
                "red hair",
                "two side up",
                "sidelocks",
                "forehead mark",
                "sharp fingernails",
                "hair bow",
            ],
        )

    def test_looks_named_only_by_a_trigger_are_told_by_their_clothes(self):
        groups = [
            "1girl, blue eyes, red ribbon, black jacket, brown cardigan, plaid skirt",
            "1girl, blue eyes, red ribbon, white shirt, plaid skirt, black boots",
        ]
        self.assertEqual(
            [item["label"] for item in lora_notes.presets(groups, [])],
            ["black jacket, brown cardigan", "white shirt, black boots"],
        )
        self.assertEqual(lora_notes.presets(groups[:1], [])[0]["label"], "1girl")

    def test_an_edited_preset_stays_as_edited(self):
        group = "1ab, white hair, red eyes, red scarf, black dress, black gloves"
        edited = group.replace("red scarf, ", "")
        self.assertEqual(lora_notes.automatic_words(f"{edited}, forest", [group]), [])


class PageTests(unittest.TestCase):
    VERSIONS = ("Anima", "Illustrious")

    def test_each_version_reads_its_own_part(self):
        text = lora_notes.page_text(PAGE)
        own = [lora_notes.own_section(text, v, self.VERSIONS) for v in self.VERSIONS]
        self.assertEqual([lora_notes.strength(part) for part in own], [1.0, 0.8])
        self.assertIsNone(lora_notes.strength(text))

    def test_ranges_and_nonsense(self):
        self.assertEqual(lora_notes.strength("Weight: 0.6-0.8"), 0.7)
        self.assertEqual(lora_notes.strength("Tested at 0.8-1.0 strength."), 0.9)
        self.assertEqual(lora_notes.strength("at standard 1.0 LoRA strength"), 1.0)
        self.assertIsNone(lora_notes.strength("weight 9, strength 0"))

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

    def test_the_file_tells_what_the_character_usually_wears(self):
        tags = {"10_x": {"1girl": 60, "red cape": 30, "hair bow": 30, "white dress": 12, "hat": 3}}
        header = {"__metadata__": {"ss_tag_frequency": json.dumps(tags)}}
        with patch(
            "ruinedfooocus.features.models.model_identity.cached_safetensors_header",
            return_value=header,
        ):
            worn = lora_notes.trained_clothes("x.safetensors")
            self.assertEqual(worn, ["red cape", "white dress"])
            left_out = lora_notes.replaced_clothes("raincoat", ["x", ", ".join(worn)], "", True)
            self.assertEqual(left_out, ["red cape", "white dress"])

    def test_a_lora_without_words_says_what_its_file_tells(self):
        tags = {"10_x": {"sampla": 40, "1girl": 40, "pink hair": 30, "hat": 3, "a" * 60: 40}}
        found, header = {}, {"__metadata__": {"ss_tag_frequency": json.dumps(tags)}}
        models = SimpleNamespace(
            offline=True,
            get_file=lambda kind, name: Path(name),
            get_models_by_path=lambda kind, path, fetch: found,
        )
        with patch(
            "ruinedfooocus.features.models.model_identity.cached_safetensors_header",
            side_effect=lambda path: header,
        ):
            read = lora_notes.notes(models, "sampla.safetensors")
            self.assertEqual((read["trained"], read["unknown"]), (["sampla", "pink hair"], True))
            header = {}
            self.assertEqual(lora_notes.notes(models, "sampla.safetensors")["trained"], [])
            found = {"modelId": "x", "trainedWords": []}
            self.assertFalse(lora_notes.notes(models, "style.safetensors")["unknown"])
            found = {"trainedWords": ["sampla"]}
            read = lora_notes.notes(models, "sampla.safetensors")
            self.assertEqual((read["trained"], read["unknown"]), ([], False))


if __name__ == "__main__":
    unittest.main()
