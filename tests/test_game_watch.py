"""Beside a game RF goes second on the card, leaves it room and lets go soon."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.app import game_watch, resource_monitor
from ruinedfooocus.backends.llama import slipped
from ruinedfooocus.core import graphics_priority

GB = 1024**3


def card_rank():
    """This process's rank on the card, as Windows tells it."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    call = ctypes.WinDLL("gdi32").D3DKMTGetProcessSchedulingPriorityClass
    call.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_int)]
    value = ctypes.c_int(-1)
    assert call(kernel.GetCurrentProcess(), ctypes.byref(value)) == 0
    return value.value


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
            everything = process.cpu_affinity()
            game_watch.calm_processor([engine.pid], "GTA5.exe")
            self.assertEqual(process.nice(), psutil.BELOW_NORMAL_PRIORITY_CLASS)
            quarter = game_watch.own_threads(len(everything))
            self.assertEqual(process.cpu_affinity(), quarter)
            game_watch.calm_processor([engine.pid], None)
            self.assertEqual(process.nice(), psutil.NORMAL_PRIORITY_CLASS)
            self.assertEqual(process.cpu_affinity(), everything)
        finally:
            engine.communicate(b"\n")
        # RF itself keeps its rank only while the card draws for it.
        rf = psutil.Process()
        before = rf.nice()
        if before == psutil.NORMAL_PRIORITY_CLASS:
            with patch.object(game_watch, "_draws_on_processor", return_value=False):
                game_watch.calm_processor([], "GTA5.exe", busy=True)
                self.assertEqual(rf.nice(), before)
                game_watch.calm_processor([], "GTA5.exe")
                self.assertEqual(rf.nice(), psutil.BELOW_NORMAL_PRIORITY_CLASS)
                game_watch.calm_processor([], None)
        self.assertEqual((rf.nice(), rf.cpu_affinity()), (before, everything))
        # An engine that is gone is forgotten.
        game_watch.calm_processor([engine.pid], "GTA5.exe")
        self.assertNotIn(engine.pid, game_watch._calmed)
        game_watch.calm_processor([], None)

    def test_the_game_keeps_three_quarters_of_the_threads(self):
        self.assertEqual(game_watch.own_threads(16), [12, 13, 14, 15])
        self.assertEqual(game_watch.own_threads(4), [2, 3])

    @unittest.skipUnless(sys.platform == "win32", "Windows ranks programs on the card")
    def test_the_rank_on_the_card_is_lowered(self):
        before = card_rank()
        graphics_priority._lowered.clear()
        try:
            self.assertTrue(graphics_priority.yield_to_others())
            self.assertEqual(card_rank(), graphics_priority.BELOW_NORMAL)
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

    def test_a_chat_model_that_does_not_fit_beside_a_game_is_not_split(self):
        from ruinedfooocus.backends.llama import context_fit, llama_server

        server = llama_server.Server.__new__(llama_server.Server)
        with (
            patch.object(context_fit, "gpu_weight_bytes", return_value=0),
            patch.object(context_fit, "needed_bytes", return_value=17 * GB),
            patch.object(
                context_fit,
                "cpu_expert_layers",
                side_effect=lambda _model, short: (20, 8 * GB) if short > 0 else (0, 0),
            ),
        ):
            split = server._experts_to_cpu("m.gguf", {}, [], 0, 9 * GB)
            self.assertEqual(split, ["--n-cpu-moe", "20"])
            game_watch._game.update(pid=10, name="GTA5.exe")
            with self.assertRaises(llama_server.GameNeedsTheCard) as caught:
                server._experts_to_cpu("m.gguf", {}, [], 0, 9 * GB)
            self.assertIn("GTA5 is running and leaves 9.0 GB", str(caught.exception))
            # A model that fits runs as always.
            self.assertEqual(server._experts_to_cpu("m.gguf", {}, [], 0, 18 * GB), [])

    def test_a_game_that_fills_the_card_stops_a_model_that_is_loading(self):
        from ruinedfooocus.backends.llama import llama_server

        def give_way(free):
            status = {"vram": {"total": 24 * GB, "free": free * GB}}
            with patch.object(resource_monitor, "status", return_value=status):
                llama_server._give_way()

        give_way(0.2)  # No game: a large model fills the card by itself.
        game_watch._game.update(pid=10, name="GTA5.exe")
        give_way(6)
        with self.assertRaises(llama_server.GameNeedsTheCard) as caught:
            give_way(0.5)
        self.assertIn("GTA5 started and needs the graphics card", str(caught.exception))


class PaceTests(unittest.TestCase):
    """RF works in short turns beside a game, and at full speed without one."""

    def run_layers(self, layers, seconds, game="GTA5.exe", share=0.5, waiting=0.0):
        """Layers of ``seconds`` on the card; ``waiting``: the game's part of each turn."""
        import torch

        from ruinedfooocus.backends.comfy.pacing import Pace

        now, work, pauses = [0.0], [0.0], []

        class Card:
            def recording(self):
                return False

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

    def test_nothing_waits_while_comfyui_records_a_graph(self):
        # A wait inside a recording broke it: music failed beside every game.
        import torch

        from ruinedfooocus.backends.comfy.pacing import Pace

        class Card:
            recorded, calls = False, []

            def recording(self):
                return self.recorded

            def mark(self):
                self.calls.append("mark")

            def finish(self, begun):
                self.calls.append("finish")
                return 0.006

        card, layer = Card(), torch.nn.Linear(2, 2)
        pace = Pace(card, lambda: "dota2.exe", 0.5, sleep=lambda _: None)
        pace(layer)
        card.recorded, card.calls = True, []
        for _ in range(20):
            pace(layer)
        self.assertEqual(card.calls, [])
        card.recorded = False  # Afterwards a new turn begins.
        for _ in range(3):
            pace(layer)
        self.assertEqual(card.calls[0], "mark")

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
            patch.object(pacing.Card, "recording", return_value=False),
            patch.object(pacing.Card, "mark", side_effect=lambda: waits.append(1)),
        ):
            before = len(torch_module._global_forward_hooks)
            handle = pacing.start()
            torch.nn.Linear(2, 2)(torch.ones(1, 2))
            handle.remove()
        self.assertEqual(len(waits), 1)
        self.assertEqual(len(torch_module._global_forward_hooks), before)

    def test_the_mesh_steps_pause_between_their_operations(self):
        from contextlib import nullcontext

        from ruinedfooocus.backends.comfy import pacing

        def node(module):
            body = {"__module__": module, "execute": classmethod(lambda cls, value: (cls, value))}
            return type("Node", (), body)

        mesh, picture = node("comfy_extras.nodes_mesh_postprocess"), node("nodes_images")
        original, playing, modes = mesh.__dict__["execute"], [True], []

        def mode(pace):
            modes.append(pace)
            return nullcontext()

        steps = pacing.Steps([mesh, mesh, picture], lambda: playing[0], "pace", mode)
        self.assertEqual(mesh.execute(3), (mesh, 3))
        self.assertEqual(picture.execute(4), (picture, 4))
        self.assertEqual(modes, ["pace"])
        playing[0] = False
        mesh.execute(5)
        self.assertEqual(modes, ["pace"])
        steps.remove()
        self.assertIs(mesh.__dict__["execute"], original)


if __name__ == "__main__":
    unittest.main()
