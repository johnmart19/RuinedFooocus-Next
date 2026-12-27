"""A song's plan that runs in a loop is written again."""

import unittest

from ruinedfooocus.backends.comfy import song_plan

HEAD = "X:1\nM:4/4\nK:Am\n"
SONG = HEAD + "|".join(f"A{n % 7}B{n % 5}c{n % 11}" for n in range(120)) + "|\nw: la la\n"
LOOP = HEAD + "|".join(("na2 na2", "na4") * 80) + "|"


class SongPlanTests(unittest.TestCase):
    def test_bars_leave_out_header_and_words(self):
        self.assertEqual(song_plan.bars("K:Am\n|: A2 B2 | c4 :|\nw: la"), ["A2 B2", "c4"])

    def test_a_loop_and_an_endless_plan_are_broken(self):
        self.assertFalse(song_plan.broken(SONG, 2800, 5000))
        self.assertTrue(song_plan.broken(SONG, 5000, 5000))
        self.assertTrue(song_plan.broken(LOOP, 900, 5000))
        self.assertFalse(song_plan.broken("A2|A2|A2|", 20, 5000))  # Too short to judge.

    def test_the_first_whole_plan_is_used(self):
        seeds, plans = [], [(LOOP, 5000), (SONG, 2800), (SONG, 100)]

        def write(seed):
            seeds.append(seed)
            return plans[len(seeds) - 1]

        self.assertEqual(song_plan.written(write, 7, 5000), SONG)
        self.assertEqual(len(set(seeds)), 2)

    def test_when_all_loop_do_not_render_a_broken_score(self):
        plans = iter([(LOOP, 5000), (SONG, 5000), (LOOP, 5000)])
        with self.assertRaisesRegex(ValueError, "ABC token limit"):
            song_plan.written(lambda _seed: next(plans), 7, 5000)

    def test_long_score_respects_the_requested_limit(self):
        from unittest.mock import Mock

        clip = Mock()
        clip.generate.return_value = [1] * 5100
        clip.decode.return_value = SONG
        song_plan.RFSongPlan().plan(clip, "folk", "", 3, "full", 8192)
        self.assertEqual(clip.generate.call_count, 1)
        self.assertEqual(clip.generate.call_args.kwargs["max_length"], 8192)

    def test_the_workflows_node_is_replaced(self):
        prompt = {"1": {"class_type": "YuE2GenerateABC", "inputs": {"seed": 1}}}
        song_plan.check_plans(prompt)
        self.assertEqual(prompt["1"], {"class_type": "RFSongPlan", "inputs": {"seed": 1}})


if __name__ == "__main__":
    unittest.main()
