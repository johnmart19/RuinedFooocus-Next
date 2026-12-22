"""Before and after a run: text encoders leave a tight card, unused memory goes back."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from ruinedfooocus.backends.comfy import workflow_runner as runner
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

    def test_nothing_happens_without_an_encoder(self):
        card = management(1, [self.image_model])
        self.assertFalse(runner._clear_encoders(card))

    def test_cleanup_never_fails_a_finished_run(self):
        card = management(1, [])
        card.soft_empty_cache.side_effect = RuntimeError("device lost")
        runner._return_memory(card)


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


if __name__ == "__main__":
    unittest.main()
