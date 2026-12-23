"""Beside a game RF goes second on the card, leaves it room and lets go soon."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.app import game_watch, resource_monitor
from ruinedfooocus.backends.llama import slipped
from ruinedfooocus.core import graphics_priority

GB = 1024**3


class GameTests(unittest.TestCase):
    def tearDown(self):
        game_watch._game.update(pid=None, name=None)

    def test_a_game_fills_the_screen_and_holds_the_card_itself(self):
        held = {10: 6 * GB, 20: 0.2 * GB, 30: 5 * GB, 40: 3 * GB}
        decide = game_watch.decide
        self.assertEqual(decide((10, "GTA5.exe"), held, set()), (10, "GTA5.exe"))
        # A full-screen window without graphics memory, RF itself, a browser, no window.
        for front in ((20, "vlc.exe"), (30, "rf.exe"), (40, "chrome.exe"), None):
            self.assertIsNone(decide(front, held, {30}))

    def test_it_counts_until_it_lets_go_of_the_card(self):
        game = (10, "GTA5.exe")
        self.assertEqual(game_watch.decide(None, {10: 5 * GB}, set(), game), game)
        self.assertIsNone(game_watch.decide(None, {}, set(), game))
        self.assertIsNone(game_watch.decide(None, {}, set(), (None, None)))

    def test_room_to_grow_only_while_it_runs(self):
        self.assertEqual(game_watch.room(24 * GB), 0)
        game_watch._game.update(pid=10, name="GTA5.exe")
        self.assertEqual(game_watch.room(24 * GB), 2 * GB)
        self.assertEqual(game_watch.room(None), 0)

    def test_models_are_released_a_minute_after_the_last_job(self):
        def reason(game, idle, busy=False):
            vram = {"rf": 10 * GB, "total": 24 * GB, "free": 8 * GB, "others": 6 * GB}
            shot = {"vram": vram, "ram": {}, "busy": busy, "game": game}
            return resource_monitor.release_reason(shot, idle, 15, 6 * GB)

        self.assertEqual(reason("GTA5.exe", 61), "GTA5.exe is running")
        self.assertIsNone(reason("GTA5.exe", 30))
        self.assertIsNone(reason("GTA5.exe", 61, busy=True))
        self.assertIsNone(reason(None, 61))

    def test_the_spill_check_finds_the_server_behind_chats_wrapper(self):
        server = SimpleNamespace(process=SimpleNamespace(pid=7), cpu_expert_bytes=int(4.9 * GB))
        wrapper = SimpleNamespace(client=server)
        slipped._tried.clear()
        vram = {"vram": {"free": 8.8 * GB, "total": 24 * GB, "shared": False}}
        with (
            patch.object(slipped, "shared_bytes", return_value=5 * GB),
            patch.object(resource_monitor, "sample", return_value=vram),
        ):
            self.assertTrue(slipped.check(wrapper, "m"))
            # The room a game may still need is not taken for the model.
            slipped._tried.clear()
            game_watch._game.update(pid=10, name="GTA5.exe")
            vram["vram"]["free"] = 7 * GB
            self.assertFalse(slipped.check(wrapper, "m"))

    @unittest.skipUnless(sys.platform == "win32", "Windows priority classes")
    def test_the_processor_goes_to_the_game_first_and_back_afterwards(self):
        import subprocess

        import psutil

        engine = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
        try:
            process = psutil.Process(engine.pid)
            process.nice(psutil.NORMAL_PRIORITY_CLASS)
            game_watch.calm_processor([engine.pid], "GTA5.exe")
            self.assertEqual(process.nice(), psutil.BELOW_NORMAL_PRIORITY_CLASS)
            game_watch.calm_processor([engine.pid], None)
            self.assertEqual(process.nice(), psutil.NORMAL_PRIORITY_CLASS)
        finally:
            engine.communicate(b"\n")
        # RF itself only when it draws on the processor.
        import os

        rf = psutil.Process()
        before = rf.nice()
        with patch.object(game_watch, "_draws_on_processor", return_value=False):
            game_watch.calm_processor([os.getpid()], "GTA5.exe")
        self.assertEqual(rf.nice(), before)
        # An engine that is gone is forgotten.
        game_watch.calm_processor([engine.pid], "GTA5.exe")
        self.assertEqual(game_watch._calmed, {})

    @unittest.skipUnless(sys.platform == "win32", "Windows ranks programs on the card")
    def test_the_rank_on_the_card_is_lowered(self):
        before = graphics_priority.get_class()
        graphics_priority._lowered.clear()
        try:
            self.assertTrue(graphics_priority.yield_to_others())
            self.assertEqual(graphics_priority.get_class(), graphics_priority.BELOW_NORMAL)
        finally:
            graphics_priority.set_class(before)
            graphics_priority._lowered.clear()

    def test_an_engine_is_asked_again_until_it_is_on_the_card(self):
        answers = iter([False, True])
        graphics_priority._lowered.clear()
        with (
            patch.object(graphics_priority.sys, "platform", "win32"),
            patch.object(graphics_priority, "set_class", return_value=True),
            patch.object(graphics_priority, "_engine", side_effect=lambda _: next(answers)) as ask,
        ):
            for _ in range(4):
                graphics_priority.yield_to_others([4321])
        self.assertEqual(ask.call_count, 2)
        graphics_priority._lowered.clear()


class PaceTests(unittest.TestCase):
    """RF works in short turns beside a game, and at full speed without one."""

    def run_layers(self, layers, seconds, game="GTA5.exe", share=0.5, waiting=0.0):
        """Layers of ``seconds`` on the card; ``waiting``: the game's part of each turn."""
        import torch

        from ruinedfooocus.backends.comfy.pacing import Pace

        now, work, pauses = [0.0], [0.0], []

        class Card:
            def mark(self):
                return work[0]

            def finish(self, begun):
                now[0] += waiting
                return work[0] - begun

        def sleep(length):
            pauses.append(round(length, 4))
            now[0] += length

        pace = Pace(Card(), lambda: game, share, sleep=sleep)
        layer = torch.nn.Linear(2, 2)
        for _ in range(layers):
            now[0] += seconds
            work[0] += seconds
            pace(layer)
        return now[0], pauses

    def test_waiting_for_the_game_neither_shrinks_turns_nor_lengthens_pauses(self):
        _, calm = self.run_layers(601, 0.0005)
        _, busy = self.run_layers(601, 0.0005, waiting=0.04)
        self.assertEqual(calm, busy)

    def test_half_of_the_time_is_left_to_the_game(self):
        took, pauses = self.run_layers(101, 0.006)
        self.assertEqual(set(pauses), {0.006})
        self.assertAlmostEqual(took, 1.2, delta=0.02)

    def test_small_layers_share_one_turn(self):
        took, pauses = self.run_layers(601, 0.0005)
        self.assertEqual(max(pauses), 0.006)
        self.assertLess(len(pauses), 70)
        self.assertAlmostEqual(took, 0.6, delta=0.03)

    def test_a_smaller_share_pauses_longer_and_never_too_long(self):
        self.assertEqual(set(self.run_layers(10, 0.01, share=0.25)[1]), {0.03})
        self.assertEqual(set(self.run_layers(4, 2.0)[1]), {0.05})

    def test_nothing_waits_without_a_game(self):
        self.assertEqual(self.run_layers(50, 0.02, game=None)[1], [])

    def test_the_share_can_be_set_and_nonsense_is_ignored(self):
        from ruinedfooocus.backends.comfy import pacing

        for text, share in (("0.25", 0.25), ("0", 0.1), ("7", 1.0), ("half", 0.5), ("nan", 0.5)):
            with patch.dict("os.environ", {"RF_GAME_SHARE": text}):
                self.assertEqual(pacing.wanted_share(), share)

    def test_a_run_is_paced_and_the_hook_goes_away_afterwards(self):
        import torch
        from torch.nn.modules import module as torch_module

        from ruinedfooocus.backends.comfy import pacing

        waits = []
        with (
            patch.object(game_watch, "WATCHES", True),
            patch.object(game_watch, "running", return_value="GTA5.exe"),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(pacing.Card, "mark", side_effect=lambda: waits.append(1)),
        ):
            before = len(torch_module._global_forward_hooks)
            handle = pacing.start()
            torch.nn.Linear(2, 2)(torch.ones(1, 2))
            handle.remove()
        self.assertEqual(len(waits), 1)
        self.assertEqual(len(torch_module._global_forward_hooks), before)


if __name__ == "__main__":
    unittest.main()
