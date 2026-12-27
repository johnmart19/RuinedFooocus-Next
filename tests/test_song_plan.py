"""YuE2's plan of a song: an endless one is written again, a repetitive one is used."""

import unittest

from ruinedfooocus.backends.comfy import song_plan

HEAD = "X:1\nM:4/4\nL:1/8\nK:Am\n"
SONG = HEAD + "".join(f"A2B2 c{number % 7}d2|e4 a{number % 5}|\n" for number in range(40))
TECHNO = HEAD + '"Am"A2A2 A2A2|"F"F2F2 F2F2|\n' * 60
LOOP = SONG + "z8|z8|\n" * 400


class SongPlanTests(unittest.TestCase):
    def test_music_that_repeats_is_used_as_it_is(self):
        for plan in (SONG, TECHNO):
            seeds = []

            def write(seed, plan=plan, seeds=seeds):
                seeds.append(seed)
                return plan, False

            self.assertEqual(song_plan.written(write, 7), plan)
            self.assertEqual(seeds, [7])

    def test_an_endless_or_empty_plan_is_written_again_with_another_seed(self):
        plans, seeds = iter([(LOOP, True), ("", False), (SONG, False)]), []

        def write(seed):
            seeds.append(seed)
            return next(plans)

        self.assertEqual(song_plan.written(write, 7), SONG)
        self.assertEqual(len(set(seeds)), 3)

    def test_without_a_finished_plan_the_song_is_still_made(self):
        kept = song_plan.written(lambda _seed: (LOOP, True), 7)
        self.assertTrue(kept.startswith(HEAD))
        self.assertLess(len(kept), len(SONG) + 10)
        self.assertTrue(kept.rstrip().endswith("|"))
        self.assertEqual(song_plan.written(lambda _seed: ("no music", True), 7), "")

    def test_stuck_needs_a_long_exact_repetition(self):
        import random

        verse = [random.Random(3).randrange(500) for _ in range(300)]
        self.assertTrue(song_plan.stuck([1, 2, 3] * 100 + verse * 6))
        # A chorus sung four times, with its bars a little different each time.
        chorus = [
            token if place % 9 else random.Random(turn * 1000 + place).randrange(500)
            for turn in range(6)
            for place, token in enumerate(verse)
        ]
        self.assertFalse(song_plan.stuck(chorus))
        self.assertFalse(song_plan.stuck([5] * 1000))  # Too short to tell.

    HEADER = (
        'X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=88\nV: Vocal clef=treble name="Vocal Melody"\n'
        'V: Ins clef=treble name="Ins Melody"\nK:C\n'
    )

    def test_a_stated_tempo_and_key_go_into_the_header(self):
        facts = {"bpm": 112, "keyscale": "F# minor", "timesignature": 6}
        header = song_plan.header_with(self.HEADER, facts)
        self.assertEqual(
            [line for line in header.split("\n") if line[:2] in ("M:", "Q:", "K:", "L:")],
            ["M:6/8", "L:1/16", "Q:1/4=112", "K:F#m"],
        )
        self.assertEqual(song_plan.header_with(self.HEADER, {}), self.HEADER)

    def test_without_words_the_instruments_play_the_melody(self):
        plan = self.HEADER + (
            '% verse\nV: Vocal\n"C"E2G2A2G2E2D2C4|"G"D8"C"z4c4-|"Am"(3E2G2A2 c12|\nV: Ins\nc4z12|Z2|\n'
            '% chorus\nV: Vocal\n"C"z16|\nV: Ins\nc16|\n'
        )
        found = song_plan.for_instruments(plan)
        self.assertIn('V: Vocal\n"C"z2z2z2z2z2z2z4|"G"z8"C"z4z4|"Am"(3z2z2z2 z12|\n', found)
        self.assertIn("V: Ins\nE2G2A2G2E2D2C4|D8z4c4-|(3E2G2A2 c12|\n", found)
        self.assertTrue(found.endswith('% chorus\nV: Vocal\n"C"z16|\nV: Ins\nc16|\n'))
        self.assertTrue(found.startswith(self.HEADER))

    def test_a_description_without_words_says_instrumental(self):
        def prompt(style, lyrics):
            return {
                "1": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": style}},
                "2": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": lyrics}},
                "3": {
                    "class_type": "YuE2GenerateABC",
                    "inputs": {"style": ["1", 0], "lyrics": ["2", 0]},
                },
                "4": {
                    "class_type": "RFYuE2Music",
                    "inputs": {"style": ["1", 0], "lyrics": ["2", 0]},
                },
            }

        for style, lyrics, wanted in (
            ("lo-fi, piano", "[Intro]\n", "Instrumental, lo-fi, piano, no vocals"),
            ("Calm instrumental piano.", "", "Calm instrumental piano, no vocals"),
            ("folk", "[Verse]\nHey", "folk"),
        ):
            graph = prompt(style, lyrics)
            song_plan.check_plans(graph)
            self.assertEqual(graph["1"]["inputs"]["value"], wanted)
            self.assertEqual(graph["3"]["class_type"], "RFSongPlan")

    def test_minimax_is_told_not_to_sing(self):
        def prompt(caption, lyrics):
            inputs = {"caption": caption, "lyrics": lyrics}
            return {"1": {"class_type": "MiniMaxMusic3TextEncode", "inputs": inputs}}

        graph = prompt("House, 124 BPM", "")
        song_plan.check_plans(graph)
        self.assertEqual(graph["1"]["inputs"]["lyrics"], song_plan.WITHOUT_WORDS)
        self.assertEqual(graph["1"]["inputs"]["caption"], f"House, 124 BPM\n{song_plan.NO_VOICE}")
        for caption, lyrics in (("Pop", "[Verse]\nHey"), ("Vocal Details: none", "[Solo]")):
            graph = prompt(caption, lyrics)
            song_plan.check_plans(graph)
            self.assertEqual(graph["1"]["inputs"], {"caption": caption, "lyrics": lyrics})

    def test_the_workflows_node_is_replaced(self):
        prompt = {"1": {"class_type": "YuE2GenerateABC", "inputs": {"seed": 1}}}
        song_plan.check_plans(prompt)
        self.assertEqual(prompt["1"]["class_type"], "RFSongPlan")


if __name__ == "__main__":
    unittest.main()
