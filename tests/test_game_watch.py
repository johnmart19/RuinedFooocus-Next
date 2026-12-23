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


if __name__ == "__main__":
    unittest.main()
