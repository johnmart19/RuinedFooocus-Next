"""Before and after a run: text encoders leave a tight card, unused memory goes back."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from ruinedfooocus.backends.comfy import workflow_runner as runner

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


if __name__ == "__main__":
    unittest.main()
