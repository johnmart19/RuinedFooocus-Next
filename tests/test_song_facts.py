"""ACE-Step's plan: what the user states stays, the model writes the rest."""

import random
import unittest

from ruinedfooocus.backends.comfy import song_facts, song_nodes, yue2_music


class StatedTests(unittest.TestCase):
    def test_tempo_key_and_metre_of_a_description(self):
        for text, found in {
            "Instrumental drum and bass, 174 BPM": {"bpm": 174},
            "E minor, 140 BPM, hard rock": {"bpm": 140, "keyscale": "E minor"},
            "a ballad in A minor with strings, 3/4": {"keyscale": "A minor", "timesignature": 3},
            "house, 120-124 bpm": {"bpm": 122},
            "key of B flat major, tempo: 88": {"bpm": 88, "keyscale": "Bb major"},
        }.items():
            self.assertEqual(song_facts.stated(text), found, text)

    def test_the_language_of_letters_only_one_has(self):
        for text, code in {
            "[Verse]\nЛети, моя пісне": "uk",
            "Мы с тобой опять одни": "ru",
            "夜のディスプレイ": "ja",
            "Город, спой мне": None,
            "Sing me home": None,
            "Мы идём, пісне": None,
        }.items():
            self.assertEqual(song_facts.language_of(text), code, text)

    def test_words_that_only_look_like_it(self):
        for text in (
            "a minor change of mood",
            "A major drop after the verse",
            "starts in C major, ends in A minor",
            "from 90 BPM to a drop at 174 BPM",
            "808 bass, 24/7 radio",
        ):
            self.assertEqual(song_facts.stated(text), {}, text)


class PlanTests(unittest.TestCase):
    def test_given_values_stay_and_the_model_writes_the_others(self):
        asked = []

        def write(text, number):
            asked.append(text)
            return [
                "caption: 'warm folk: soft guitar'\nduration: 95\nkeyscale: C major\n",
                "language: no\ntimesignature: 4\n",
            ][number]

        plan, text = song_facts.written(write, {"bpm": 88, "keyscale": "G major"})
        self.assertIn("caption: 'warm folk: soft guitar'\n", text)
        self.assertEqual(plan["bpm"], 88)
        self.assertEqual(plan["keyscale"], "G major")
        self.assertEqual((plan["duration"], plan["language"], plan["timesignature"]), (95, "no", 4))
        self.assertEqual(asked[0], "bpm: 88\n")
        self.assertTrue(asked[1].endswith("keyscale: G major\n"))

    def test_a_value_the_model_may_not_write_is_asked_again(self):
        answers = iter(["bpm: 9000\n", "bpm: 90\n", "caption: calm piano piece\n"])
        rest = {"duration": 60, "keyscale": "C major", "language": "en", "timesignature": 4}
        plan, _ = song_facts.written(lambda _text, _number: next(answers), rest)
        self.assertEqual(plan["bpm"], 90)
        self.assertIsNone(song_facts.written(lambda _text, _number: "?", {}))

    def test_a_model_without_a_caption_gets_the_users(self):
        rest = "duration: 149\nkeyscale: F minor\nlanguage: unknown\ntimesignature: 4\n"
        plan, _ = song_facts.written(lambda _text, _number: rest, {"bpm": 174}, "fast  drums: loud")
        self.assertEqual(plan["caption"], "fast drums: loud")
        self.assertEqual((plan["bpm"], plan["duration"], plan["keyscale"]), (174, 149, "F minor"))

    def test_a_chorus_sung_again_is_not_stuck(self):
        dice = random.Random(5)
        verse, chorus = ([dice.randrange(64000) for _ in range(150)] for _ in range(2))
        again = [one if place % 2 else dice.randrange(64000) for place, one in enumerate(chorus)]
        self.assertFalse(song_facts.stuck(verse + chorus + verse[::-1] + again))
        self.assertTrue(song_facts.stuck(verse + chorus + chorus))
        self.assertTrue(song_facts.stuck(verse + [1, 2, 3, 4] * 50))
        self.assertFalse(song_facts.stuck([]))


class GraphTests(unittest.TestCase):
    def prompt(self, cfg):
        return {
            "1": {
                "class_type": "TextEncodeAceStepAudio1.5",
                "inputs": {"tags": "t", "lyrics": "la", "bpm": 120, "duration": 120},
            },
            "2": {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": 120}},
            "3": {"class_type": "KSampler", "inputs": {"cfg": cfg, "model": ["9", 0]}},
        }

    def test_the_authors_tempo_and_key_are_not_used(self):
        prompt = self.prompt(1)
        song_nodes.adapt(prompt)
        self.assertEqual(prompt["1"]["class_type"], "RFTextEncodeAceStepAudio")
        self.assertEqual(prompt["1"]["inputs"]["bpm"], 0)
        self.assertNotIn("duration", prompt["1"]["inputs"])
        self.assertEqual(prompt["2"]["inputs"]["seconds"], ["1", 1])
        self.assertEqual(prompt["3"]["inputs"]["model"], ["9", 0])

    def test_models_with_guidance_get_the_projected_one(self):
        prompt = self.prompt(7)
        song_nodes.adapt(prompt)
        self.assertEqual(prompt["3"]["inputs"]["model"], ["3:guide", 0])
        self.assertEqual(prompt["3:guide"]["inputs"]["model"], ["9", 0])

    def test_projected_guidance_is_short_and_across_the_prompt(self):
        import torch

        wanted, plain = torch.randn(1, 4, 50) * 9, torch.randn(1, 4, 50) * 9
        step = song_nodes.projected(wanted, plain, {"average": None}, -0.75, 2.5)
        self.assertTrue((step.norm(dim=-1) <= 2.5001).all())
        self.assertLess((step * wanted).sum(-1).abs().max().item(), 1e-2)


class GuidanceTests(unittest.TestCase):
    def test_a_cover_with_ftw_gets_its_own_values(self):
        def cover(file, **inputs):
            return {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": file}},
                "2": {
                    "class_type": "YuE2GenerateMusic",
                    "inputs": {
                        "clip": ["1", 1],
                        "temperature": 1,
                        "repetition_penalty": 1.2,
                        **inputs,
                    },
                },
            }

        prompt = cover("yue2_rs_ftw_4.6b_bf16.safetensors", repetition_penalty=1.1)
        yue2_music.adapt(prompt)
        found = prompt["2"]
        self.assertEqual(found["class_type"], "RFYuE2Music")
        self.assertEqual(found["inputs"]["temperature"], 0.92)
        self.assertEqual(found["inputs"]["repetition_penalty"], 1.1)
        self.assertEqual(found["inputs"]["lyrics_guidance"], 1.6)
        prompt = cover("yue2_3b_int8_convrot.safetensors", lyrics="[Verse]\nHey")
        yue2_music.adapt(prompt)
        self.assertEqual(prompt["2"]["class_type"], "YuE2GenerateMusic")

    def test_the_streams_of_style_and_words(self):
        self.assertEqual(yue2_music.streams(1.0, 1.0), {"full": 1.0})
        self.assertEqual(yue2_music.streams(1.5, 1.5), {"full": 1.5, "bare": -0.5})
        three = yue2_music.streams(2.4, 1.6)
        self.assertEqual(list(three), ["full", "wordless", "bare"])
        self.assertAlmostEqual(sum(three.values()), 1)


if __name__ == "__main__":
    unittest.main()
