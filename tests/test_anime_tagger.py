"""Character-aware anime tagging: thresholds, prompt formatting and Auto routing."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ruinedfooocus.features.image_processing import anime_tagger as tagger
from ruinedfooocus.features.image_processing import interrogate

ROWS = [
    {"name": "solo", "category": "0", "ips": ""},
    {"name": "long_hair", "category": "0", "ips": ""},
    {"name": "1girl", "category": "0", "ips": ""},
    {"name": "virtuosa_(arknights)", "category": "4", "ips": '["arknights"]'},
    {"name": "bow_(music)", "category": "0", "ips": ""},
    {"name": ":p", "category": "0", "ips": ""},
    {"name": "^_^", "category": "0", "ips": ""},
    {"name": "texas_(arknights)", "category": "4", "ips": '["arknights"]'},
    {"name": "red_eyes", "category": "0", "ips": ""},
]
SCORES = [0.97, 0.9, 0.99, 0.996, 0.6, 0.5, 0.45, 0.4, 0.1]


class FakeSession:
    def __init__(self, scores):
        self.scores = np.asarray([scores], dtype=np.float32)
        self.inputs = []

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, outputs, feeds):
        self.inputs.append(feeds["input"])
        return [self.scores]


class AnimeTaggerTests(unittest.TestCase):
    def setUp(self):
        self.session = FakeSession(SCORES)
        thresholds = {"0": 0.3, "4": 0.85}
        self.enterContext(
            patch.object(
                tagger,
                "tagger_model",
                return_value=(self.session, "prediction", ROWS, thresholds),
            )
        )
        self.image = Image.new("RGBA", (30, 50), (0, 0, 0, 0))

    def test_thresholds_split_characters_series_and_general_tags(self):
        result = tagger.tag_image(self.image)
        [(name, score, series)] = result.characters
        self.assertEqual((name, series), ("virtuosa_(arknights)", ["arknights"]))
        self.assertAlmostEqual(score, 0.996, places=5)
        self.assertEqual(result.series, ["arknights"])
        self.assertEqual([t for t, _ in result.general][:3], ["1girl", "solo", "long_hair"])
        self.assertNotIn("red_eyes", [t for t, _ in result.general])
        # Transparent pixels become white, then the model's 448 px [-1, 1] layout.
        pixels = self.session.inputs[0]
        self.assertEqual(pixels.shape, (1, 3, 448, 448))
        self.assertAlmostEqual(float(pixels.max()), 1.0, places=5)

    def test_prompt_puts_count_then_character_and_series_and_escapes_weights(self):
        text = tagger.format_tags(tagger.tag_image(self.image))
        self.assertEqual(
            text,
            "1girl, solo, virtuosa \\(arknights\\), arknights, long hair, bow \\(music\\), :p, ^_^",
        )

    def test_identity_hint_names_the_character_once(self):
        result = tagger.tag_image(self.image)
        self.assertEqual(tagger.identity_hint(result), "Virtuosa (Arknights)")
        result.characters = [("miyamizu_mitsuha", 0.99, ["kimi_no_na_wa."])]
        self.assertEqual(tagger.identity_hint(result), "Miyamizu Mitsuha from Kimi No Na Wa.")
        result.characters = []
        self.assertEqual(tagger.identity_hint(result), "")

    def test_auto_uses_tags_for_tag_style_and_names_characters_in_prose(self):
        with (
            patch(
                "ruinedfooocus.features.prompting.image_to_prompt.resolve_vision_model",
                return_value=None,
            ),
            patch.object(
                interrogate, "florence_look", return_value="a girl with a cello"
            ) as florence,
        ):
            tags = interrogate.auto_look(self.image, "auto", None, style="tags")
            self.assertTrue(tags.startswith("1girl, solo, virtuosa \\(arknights\\)"))
            florence.assert_not_called()
            prose = interrogate.auto_look(self.image, "auto", None, style="detailed")
            self.assertEqual(prose, "Virtuosa (Arknights), a girl with a cello")

    def test_auto_tells_the_vision_llm_who_the_character_is(self):
        with (
            patch(
                "ruinedfooocus.features.prompting.image_to_prompt.resolve_vision_model",
                return_value="/models/vision.gguf",
            ),
            patch.object(interrogate, "vlm_look", return_value="vlm prose") as vlm,
        ):
            self.assertEqual(
                interrogate.auto_look(
                    self.image, "auto", None, style="cinematic", extra_instructions="Keep it short."
                ),
                "vlm prose",
            )
        extra = vlm.call_args.kwargs["extra_instructions"]
        self.assertTrue(extra.startswith("Keep it short."))
        self.assertIn("Virtuosa (Arknights)", extra)
        # Confident details help the captioner name props it would otherwise guess.
        self.assertIn("long hair, bow (music), :p", extra)
        self.assertNotIn("1girl", extra)
        self.assertNotIn("^_^", extra)  # Below the 0.5 detail threshold.

    def test_auto_falls_back_when_the_tagger_cannot_run(self):
        with (
            patch.object(tagger, "tagger_model", side_effect=RuntimeError("offline")),
            patch(
                "ruinedfooocus.features.prompting.image_to_prompt.resolve_vision_model",
                return_value=None,
            ),
            patch.object(interrogate, "florence_look", return_value="florence tags"),
            self.assertLogs(level="WARNING"),
        ):
            self.assertEqual(
                interrogate.auto_look(self.image, "auto", None, style="tags"), "florence tags"
            )

    def test_anime_engine_is_selectable_and_offered_in_the_describe_panel(self):
        from ruinedfooocus.features.prompting.image_to_prompt import ENGINE_CHOICES

        self.assertIn("anime", interrogate.looks)
        self.assertIn("anime", [value for _, value in ENGINE_CHOICES])
        self.assertTrue(interrogate.anime_look(self.image, "anime", None).startswith("1girl, solo"))

    def test_switching_recognition_off_skips_the_tagger(self):
        with (
            patch(
                "ruinedfooocus.features.prompting.image_to_prompt.resolve_vision_model",
                return_value=None,
            ),
            patch.object(interrogate, "florence_look", return_value="florence tags"),
            patch.object(interrogate, "_anime_tags") as tagger_call,
        ):
            self.assertEqual(
                interrogate.auto_look(self.image, "auto", None, style="tags", anime_tagger=False),
                "florence tags",
            )
            self.assertIsNone(interrogate._identity(self.image, False))
        tagger_call.assert_not_called()

    def test_auto_prefers_the_anime_vision_model_for_anime_images(self):
        joy = "/models/vision/Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf"
        with (
            patch(
                "ruinedfooocus.features.prompting.image_to_prompt.resolve_vision_model",
                return_value="/models/vision/other.gguf",
            ),
            patch(
                "ruinedfooocus.features.prompting.image_to_prompt.installed_vision_models",
                return_value=[("other", "/models/vision/other.gguf"), ("joy", joy)],
            ),
            patch("ruinedfooocus.features.chat.llama_models.local_models", return_value={}),
            patch.object(interrogate, "vlm_look", return_value="prose") as vlm,
        ):
            interrogate.auto_look(self.image, "auto", None, style="detailed")
            self.assertEqual(vlm.call_args.kwargs["vision_model"], joy)
            # An explicit model choice is kept.
            interrogate.auto_look(
                self.image, "auto", None, style="detailed", vision_model="/models/vision/other.gguf"
            )
            self.assertEqual(vlm.call_args.kwargs["vision_model"], "/models/vision/other.gguf")

    def test_series_specific_details_stay_out_of_prose_hints(self):
        result = tagger.TagResult(
            characters=[("virtuosa_(arknights)", 0.99, ["arknights"])],
            general=[("1girl", 0.9), ("originium_arts_(arknights)", 0.8), ("cello", 0.8)],
        )
        hint = tagger.vision_hint(result)
        self.assertIn("details (they may be incomplete; trust the image): cello.", hint)
        self.assertNotIn("originium", hint)
        # Tag prompts keep them: anime checkpoints know these tags.
        self.assertIn("originium arts \\(arknights\\)", tagger.format_tags(result))

    def test_photos_get_only_the_name_and_no_anime_details(self):
        photo = tagger.TagResult(
            characters=[("someone_(series)", 0.9, ["series"])],
            general=[("1girl", 0.9), ("realistic", 0.8), ("smile", 0.7)],
        )
        hint = tagger.vision_hint(photo)
        self.assertIn("Someone (Series)", hint)
        self.assertNotIn("smile", hint)
        self.assertEqual(tagger.vision_hint(None), "")

    def test_photos_are_not_treated_as_anime(self):
        result = tagger.TagResult(general=[("1girl", 0.9), ("realistic", 0.8)])
        self.assertFalse(tagger.looks_anime(result))
        self.assertTrue(tagger.looks_anime(tagger.TagResult(general=[("1girl", 0.9)])))
        self.assertFalse(tagger.looks_anime(None))


if __name__ == "__main__":
    unittest.main()
