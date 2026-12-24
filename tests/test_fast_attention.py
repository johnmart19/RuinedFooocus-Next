"""INT8 attention: split like PyTorch's so the desktop keeps being drawn, and only for
the model families it was compared on."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ruinedfooocus.backends.comfy import fast_attention


class Patcher:
    def __init__(self, family, override=None):
        self.model = SimpleNamespace(model_config=type(family, (), {})())
        self.model_options = {"transformer_options": {}}
        if override:
            self.model_options["transformer_options"]["optimized_attention_override"] = override

    def set_model_optimized_attention(self, function):
        self.model_options["transformer_options"]["optimized_attention_override"] = function

    @property
    def chosen(self):
        return self.model_options["transformer_options"].get("optimized_attention_override")


class FastAttentionTests(unittest.TestCase):
    def setUp(self):
        self.kernel = lambda q, k, v, *, scale=None, attn_mask=None: q
        self.int8 = lambda *args: None
        self.int8.container_function = object()
        self.attention = types.ModuleType("comfy.ldm.modules.attention")
        self.attention.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE = True
        self.attention.attention_comfy_kitchen_int8 = self.int8
        self.sd = types.ModuleType("comfy.sd")
        self.sd.load_diffusion_model_state_dict = lambda patcher: patcher
        self.sd.load_state_dict_guess_config = lambda patcher: (patcher, None, None, None)
        self.kitchen = types.ModuleType("comfy_kitchen")
        self.kitchen.int8_attention = self.kernel
        self.flags = types.ModuleType("comfy.cli_args")
        self.flags.args = SimpleNamespace(use_ck_attention=False)
        modules = {
            "comfy": types.ModuleType("comfy"),
            "comfy.ldm": types.ModuleType("comfy.ldm"),
            "comfy.ldm.modules": types.ModuleType("comfy.ldm.modules"),
            "comfy.ldm.modules.attention": self.attention,
            "comfy.sd": self.sd,
            "comfy.cli_args": self.flags,
            "comfy_kitchen": self.kitchen,
        }
        modules["comfy"].sd = self.sd
        modules["comfy"].ldm = modules["comfy.ldm"]
        modules["comfy.ldm"].modules = modules["comfy.ldm.modules"]
        modules["comfy.ldm.modules"].attention = self.attention
        for item in (
            patch.dict(sys.modules, modules),
            patch.object(torch.version, "hip", "10.2"),
            patch.object(fast_attention, "FAMILIES", frozenset({"Compared"})),
        ):
            item.start()
            self.addCleanup(item.stop)

    def test_only_compared_families_get_it(self):
        self.assertTrue(fast_attention.install())
        self.assertIs(
            self.sd.load_diffusion_model_state_dict(Patcher("Compared")).chosen, self.int8
        )
        self.assertIsNone(self.sd.load_diffusion_model_state_dict(Patcher("Other")).chosen)
        found = self.sd.load_state_dict_guess_config(Patcher("Compared"))
        self.assertIs(found[0].chosen, self.int8)
        self.assertEqual(self.sd.load_state_dict_guess_config(None)[0], None)

    def test_the_users_own_setting_stays(self):
        fast_attention.install()
        self.flags.args.use_pytorch_cross_attention = True
        self.assertIsNone(self.sd.load_diffusion_model_state_dict(Patcher("Compared")).chosen)

    def test_a_choice_already_made_stays(self):
        fast_attention.install()
        mine = object()
        self.assertIs(
            self.sd.load_diffusion_model_state_dict(Patcher("Compared", mine)).chosen, mine
        )

    def test_it_is_installed_once_and_never_runs_as_one_piece(self):
        fast_attention.install()
        wrapped, loader = self.kitchen.int8_attention, self.sd.load_diffusion_model_state_dict
        fast_attention.install()
        self.assertIs(self.kitchen.int8_attention, wrapped)
        self.assertIs(self.sd.load_diffusion_model_state_dict, loader)
        self.assertIsNone(self.int8.container_function)

    def test_other_cards_keep_pytorchs(self):
        with patch.object(torch.version, "hip", None):
            self.assertFalse(fast_attention.install())
        self.assertIs(self.kitchen.int8_attention, self.kernel)

    def test_big_calls_run_in_parts_and_masked_ones_whole(self):
        calls = []

        class Fake:
            """A tensor's shape on a graphics card."""

            ndim, is_cuda, device = 4, True, "cuda:0"

            def __init__(self, tokens):
                self.shape = (1, 24, tokens, 128)

            def chunk(self, parts, dim):
                return [Fake(self.shape[2] // parts) for _ in range(parts)]

        run = fast_attention._in_parts(lambda q, k, v, **_: calls.append(q.shape[2]))
        device = SimpleNamespace(multi_processor_count=96)
        with (
            patch.object(torch.cuda, "get_device_properties", return_value=device),
            patch.object(torch, "cat", side_effect=lambda parts, dim: None),
        ):
            run(Fake(4096), Fake(4096), None)
            self.assertEqual(calls, [4096])
            calls.clear()
            run(Fake(27280), Fake(27280), None)
            self.assertEqual(len(calls), 11)
            calls.clear()
            run(Fake(27280), Fake(27280), None, attn_mask=object())
            self.assertEqual(calls, [27280])


if __name__ == "__main__":
    unittest.main()
