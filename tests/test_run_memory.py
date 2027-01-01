"""Before and after a run: text encoders leave a tight card, unused memory goes back."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ruinedfooocus.backends.comfy import model_paths, workflow_runner as runner
from ruinedfooocus.features.generation import comfy_templates as ct

GB = 1024**3


def management(free, models):
    return SimpleNamespace(
        current_loaded_models=models,
        get_torch_device=lambda: "gpu",
        get_total_memory=lambda _device: 24 * GB,
        get_free_memory=lambda _device: free * GB,
        extra_reserved_memory=lambda: 6 * GB,
        free_memory=MagicMock(),
        soft_empty_cache=MagicMock(),
    )


class RunMemoryTests(unittest.TestCase):
    def setUp(self):
        encoder = SimpleNamespace(model=SimpleNamespace(encode_token_weights=None))
        self.encoder = SimpleNamespace(model=encoder)
        self.image_model = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace()))

    def test_encoders_leave_a_tight_card_and_the_image_model_stays(self):
        card = management(14, [self.encoder, self.image_model])
        self.assertTrue(runner._clear_encoders(card))
        self.assertEqual(card.free_memory.call_args.kwargs["keep_loaded"], [self.image_model])
        card.soft_empty_cache.assert_called_once()

    def test_a_card_with_room_keeps_them_for_the_next_prompt(self):
        card = management(20, [self.encoder, self.image_model])
        self.assertFalse(runner._clear_encoders(card))
        card.free_memory.assert_not_called()

    def test_the_setting_decides_over_the_free_memory(self):
        for choice, free, cleared in (
            ("Keep on GPU", 2, False),
            ("Offload after encoding", 23, True),
        ):
            card = management(free, [self.encoder, self.image_model])
            with patch.object(runner, "_encoder_choice", return_value=choice):
                self.assertEqual(runner._clear_encoders(card), cleared)
            self.assertEqual(card.free_memory.called, cleared)

    def test_nothing_happens_without_an_encoder(self):
        card = management(1, [self.image_model])
        self.assertFalse(runner._clear_encoders(card))

    def test_cleanup_never_fails_a_finished_run(self):
        card = management(1, [])
        card.soft_empty_cache.side_effect = RuntimeError("device lost")
        runner._return_memory(card)


class FailedRunTests(unittest.TestCase):
    def run_with(self, folder, execute):
        """``runner.run`` of one save node whose executor does ``execute(prefix)``."""
        from ruinedfooocus.backends.comfy import pacing, vram_budget

        card = management(20, [])
        card.is_amd = lambda: False
        card.interrupt_current_processing = lambda _value: None
        utils = SimpleNamespace(
            PROGRESS_BAR_HOOK=None, set_progress_bar_global_hook=lambda _hook: None
        )
        server = SimpleNamespace(
            node_replace_manager=SimpleNamespace(apply_replacements=lambda _prompt: None),
            events=None,
        )
        self.watch = MagicMock()
        prompt = {"1": {"class_type": "SaveImage", "inputs": {"filename_prefix": "x"}}}
        executor = SimpleNamespace(
            execute=lambda graph, *_: execute(graph["1"]["inputs"]["filename_prefix"])
        )
        modules = {
            "comfy": SimpleNamespace(model_management=card, utils=utils),
            "comfy.model_management": card,
            "comfy.utils": utils,
            "folder_paths": SimpleNamespace(
                get_temp_directory=lambda: str(folder / "temp"),
                get_directory_by_type=lambda kind: str(folder / kind),
            ),
        }
        with (
            patch.dict("sys.modules", modules),
            patch.object(runner, "_server", server),
            patch.object(runner, "ensure_builtin_nodes"),
            patch.object(runner, "validation_errors", return_value=[]),
            patch.object(model_paths, "use_rf_folders", return_value=folder),
            patch.object(runner, "_get_executor", return_value=executor),
            patch.object(runner, "damaged_model_files", return_value=[]),
            patch.object(vram_budget, "Watch", return_value=self.watch),
            patch.object(pacing, "start", return_value=None),
        ):
            return runner.run(prompt, ["1"], openvino=False)

    def test_a_failed_run_leaves_no_files_and_other_runs_keep_theirs(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "rf-other_00001_.png").touch()

            def execute(prefix):
                (folder / f"{prefix}_00001_.png").touch()
                failed = ("execution_error", {"exception_message": "no room"})
                return SimpleNamespace(success=False, status_messages=[failed])

            with self.assertRaisesRegex(runner.WorkflowError, "no room"):
                self.run_with(folder, execute)
            self.assertEqual([file.name for file in folder.iterdir()], ["rf-other_00001_.png"])
        self.watch.__exit__.assert_called_once()

    def test_pictures_of_preview_nodes_go_when_the_run_ends(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "temp" / "deep").mkdir(parents=True)

            def execute(_prefix):
                for file in ("ComfyUI_temp_a.png", "deep/b.png", "wanted.png"):
                    (folder / "temp" / file).touch()
                saved = {"images": [{"filename": "wanted.png", "type": "temp"}]}
                return SimpleNamespace(success=True, history_result={"outputs": {"1": saved}})

            files = self.run_with(folder, execute)
            self.assertEqual(files, [folder / "temp" / "wanted.png"])
            left = [file.name for file in (folder / "temp").rglob("*") if file.is_file()]
            self.assertEqual(left, ["wanted.png"])

    def test_comfyui_works_inside_rfs_cache(self):
        chosen = {}
        folder_paths = SimpleNamespace(
            **{
                f"set_{kind}_directory": lambda path, kind=kind: chosen.update({kind: path})
                for kind in ("input", "output", "temp", "user")
            }
        )
        with (
            tempfile.TemporaryDirectory() as name,
            patch.dict("os.environ", {"RF_DATA_DIR": name}),
            patch.dict("sys.modules", {"folder_paths": folder_paths}),
        ):
            output = model_paths.use_rf_folders()
            cache = (Path(name) / "cache").resolve()
            self.assertEqual(str(output), chosen["output"])
            self.assertEqual(set(chosen), {"input", "output", "temp", "user"})
            for path in chosen.values():
                self.assertEqual(Path(path).resolve().parent, cache)
                self.assertTrue(Path(path).is_dir())


class WorkingMemoryTests(unittest.TestCase):
    def test_the_desktop_keeps_its_share_on_every_card(self):
        from ruinedfooocus.backends.comfy.vram_budget import ceiling_margin

        for size, least, most in ((4, 0.5, 0.5), (8, 0.6, 0.7), (12, 1, 1), (24, 1.5, 1.5)):
            margin = ceiling_margin(size * GB) / GB
            self.assertTrue(least <= margin <= most, f"{size} GB: {margin}")

    def test_an_unused_second_reference_leaves_the_graph(self):
        prompt = {
            "1": {"class_type": "LoadImage", "inputs": {}},
            "2": {"class_type": "LoadImage", "inputs": {}},
            "3": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0]}},
            "4": {"class_type": "VAEEncode", "inputs": {"pixels": ["2", 0]}},
            "5": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["9", 0], "latent": ["3", 0]}},
            "6": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["5", 0], "latent": ["4", 0]}},
            "7": {"class_type": "CFGGuider", "inputs": {"positive": ["6", 0]}},
        }  # fmt: skip
        ct._drop_spare_references(prompt, ["2"])
        self.assertNotIn("6", prompt)
        self.assertEqual(prompt["7"]["inputs"]["positive"], ["5", 0])
        ct._drop_spare_references(prompt, [])
        self.assertIn("5", prompt)

    def test_a_run_that_does_not_fit_gives_up_its_cache_once(self):
        prompt = {
            "1": {"class_type": "UNETLoader", "inputs": {}},
            "2": {"class_type": "FluxKVCache", "inputs": {"model": ["1", 0]}},
            "3": {"class_type": "CFGGuider", "inputs": {"model": ["2", 0]}},
        }
        self.assertTrue(ct._use_less_memory(prompt))
        self.assertEqual(prompt["3"]["inputs"]["model"], ["1", 0])
        self.assertFalse(ct._use_less_memory(prompt))

    def test_a_picture_that_does_not_fit_is_decoded_in_smaller_tiles(self):
        prompt = {
            "1": {"class_type": "KSampler", "inputs": {}},
            "2": {"class_type": "VAEDecode", "inputs": {"samples": ["1", 0]}},
        }
        self.assertFalse(ct._decode_in_small_tiles(prompt, "KSampler"))
        self.assertFalse(ct._decode_in_small_tiles(prompt, None))
        self.assertEqual(prompt["2"]["class_type"], "VAEDecode")
        for size in (192, 128):
            self.assertTrue(ct._decode_in_small_tiles(prompt, prompt["2"]["class_type"]))
            node = prompt["2"]
            self.assertEqual(node["class_type"], "VAEDecodeTiled")
            self.assertEqual(
                (node["inputs"]["tile_size"], node["inputs"]["overlap"]), (size, size // 4)
            )
            self.assertEqual(node["inputs"]["samples"], ["1", 0])
        self.assertFalse(ct._decode_in_small_tiles(prompt, "VAEDecodeTiled"))


class StepPaceTests(unittest.TestCase):
    """A run that slips into system RAM freezes the PC: it is noticed by its steps."""

    def run_steps(self, *seconds):
        now = [0.0]
        pace = ct.StepPace(("klein", "edit", (5, 3)), clock=lambda: now[0])
        pace.begin(1)
        for value, took in enumerate(seconds, 1):
            now[0] += took
            if pace.step(value, 4):
                return value
        return None

    def setUp(self):
        ct.StepPace.best.clear()

    def test_steps_ten_times_slower_than_before_are_noticed(self):
        self.assertIsNone(self.run_steps(6.4, 2.3, 2.3, 2.3))
        self.assertEqual(self.run_steps(34.6, 23.5, 23.8, 23.0), 2)
        self.assertEqual(self.run_steps(7.0, 23.5, 23.8, 23.0), 2)
        self.assertEqual(self.run_steps(90.0, 23.5), 1)

    def test_a_longer_clip_is_other_work_and_a_new_seed_is_not(self):
        def clip(frames, seed):
            values = {"length": frames, "noise_seed": seed, "model": ["1", 0]}
            return ct.workload({"5": {"class_type": "EmptyVideo", "inputs": values}})

        self.assertEqual(clip(49, 1), clip(49, 2))
        self.assertNotEqual(clip(49, 1), clip(121, 1))

    def test_loading_the_models_in_the_first_step_is_not_a_full_card(self):
        self.assertIsNone(self.run_steps(4.8, 2.1, 2.1, 2.0))
        self.assertIsNone(self.run_steps(35.0, 3.6, 3.7, 3.6))

    def test_a_pause_is_no_slow_step(self):
        # A picture paused for longer than 8 seconds was drawn again from its first step.
        now = [0.0]
        pace = ct.StepPace(("anima", "t2i", (4, 4)), clock=lambda: now[0])
        pace.begin(1)
        for value in range(1, 8):
            now[0] += 0.7
            self.assertFalse(pace.step(value, 20), value)
            now[0] += 600 if value == 4 else 0  # The worker waits while the job is paused.
            pace.go_on()
        now[0] += 20
        self.assertTrue(pace.step(8, 20))

    def test_a_paused_run_goes_on_where_it_was(self):
        now, runs = [0.0], []

        def run(_prompt, _outputs, progress, check_cancelled, stage, **_):
            runs.append(1)
            stage("Generating", 1, 1)
            for value in range(1, 9):
                now[0] += 0.7
                progress(value, 8, None)
                if check_cancelled():
                    raise ct.workflow_runner.WorkflowError("execution_interrupted")
            return []

        def callback(step, *_):
            now[0] += 60 if step == 5 else 0

        callback.stage = lambda *_: None
        made = ct.pipeline("image_test")
        pace = ct.StepPace
        with (
            patch.object(ct.workflow_runner, "run", side_effect=run),
            patch.object(ct, "StepPace", lambda key: pace(key, clock=lambda: now[0])),
            patch.object(ct, "safe_template_kind", return_value="image"),
        ):
            made._run({"width": 1024, "height": 1024, "steps": 8}, callback, {}, [])
        self.assertEqual(len(runs), 1)

    def test_steps_beside_a_game_are_neither_judged_nor_remembered(self):
        # RF took its own pauses for a full card and drew the picture again.
        now = [0.0]
        pace = ct.StepPace(("anima", "t2i", (4, 4)), clock=lambda: now[0])
        pace.begin(1)
        for value, seconds, shared in (
            (1, 5, False),
            (2, 1, False),
            (3, 20, True),
            (4, 30, True),
            (5, 25, False),  # The game ended during this step.
            (6, 1, False),
        ):
            now[0] += seconds
            self.assertFalse(pace.step(value, 30, shared=shared), value)
        now[0] += 20
        self.assertTrue(pace.step(7, 30))

    def test_a_slow_model_and_a_busy_moment_are_left_alone(self):
        self.assertIsNone(self.run_steps(40, 19, 19, 19))
        self.assertIsNone(self.run_steps(45, 25, 19, 40))


class ModelsInRamTests(unittest.TestCase):
    """Weights that are not on the card: from RAM, or from the disk on a small PC."""

    def keeps(self, ram, windows=True, **flags):
        import sys
        from unittest.mock import patch

        from ruinedfooocus.backends.comfy import comfy_compat

        calls = []

        def read(*_args, **_kwargs):
            calls.append(1)
            return True

        memory = SimpleNamespace(read_tensor_file_slice_into=read)
        manager = SimpleNamespace(DISABLE_PINNED_MEMORY=windows, WINDOWS=windows)
        args = SimpleNamespace(**{"fast_disk": False, "disable_fast_disk": False, **flags})
        package = SimpleNamespace(memory_management=memory, model_management=manager)
        modules = {
            "comfy": package,
            "comfy.memory_management": memory,
            "comfy.model_management": manager,
            "comfy.cli_args": SimpleNamespace(args=args),
        }
        with patch.dict(sys.modules, modules):
            return comfy_compat.keep_weights_in_ram(ram * GB), memory, calls

    def test_auto_goes_by_the_ram_and_the_setting_wins(self):
        self.assertTrue(self.keeps(128)[0])
        self.assertFalse(self.keeps(16)[0])
        self.assertTrue(self.keeps(16, disable_fast_disk=True)[0])
        self.assertFalse(self.keeps(128, fast_disk=True)[0])

    def test_a_copy_to_the_card_comes_from_the_file_cache(self):
        _, memory, calls = self.keeps(128)
        tensor = SimpleNamespace(untyped_storage=SimpleNamespace)  # Not from a model file.
        on_card = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        self.assertFalse(memory.read_tensor_file_slice_into(tensor, on_card))
        self.assertEqual(calls, [])
        in_ram = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        self.assertTrue(memory.read_tensor_file_slice_into(tensor, in_ram))

    def test_linux_fills_its_pinned_ram_from_the_file_cache_too(self):
        kept, memory, calls = self.keeps(64, windows=False)
        self.assertTrue(kept)
        in_ram = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        self.assertFalse(memory.read_tensor_file_slice_into(SimpleNamespace(), in_ram))
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
