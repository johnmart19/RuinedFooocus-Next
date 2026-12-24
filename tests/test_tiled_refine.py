"""Pictures beyond a model's size are refined in overlapping, blended tiles."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

from ruinedfooocus.backends.comfy.rf_nodes import RFTiledModel, guides_cut, tile_starts

COMFY = Path(__file__).parents[1] / "repositories" / "ComfyUI"


class Model:
    def __init__(self):
        self.model = SimpleNamespace(latent_format=SimpleNamespace(spacial_downscale_ratio=8))
        self.model_options = {}

    def clone(self):
        return self

    def set_model_unet_function_wrapper(self, wrapper):
        self.wrapper = wrapper


class TiledRefineTests(unittest.TestCase):
    def run_tiled(self, shape, whole=1.0, **conditions):
        model = Model()
        RFTiledModel().patch(model, 1024, 128, whole)
        seen = []

        def apply_model(latent, _timestep, **values):
            seen.append((tuple(latent.shape[-2:]), {k: tuple(v.shape) for k, v in values.items()}))
            return latent * 2

        latent = torch.rand(shape)
        result = model.wrapper(
            apply_model, {"input": latent, "timestep": torch.zeros(1), "c": conditions}
        )
        return latent, result, seen

    def test_tiles_cover_the_whole_length(self):
        for length in (128, 129, 200, 384, 512, 777):
            starts = tile_starts(length, 128, 16)
            self.assertEqual((starts[0], starts[-1] + min(128, length)), (0, length))
            for one, two in zip(starts, starts[1:], strict=False):
                self.assertLessEqual(two, one + 128 - 16)

    def test_blended_tiles_give_the_same_result_as_the_whole(self):
        for shape in ((2, 16, 384, 512), (1, 16, 1, 300, 420)):
            latent, result, seen = self.run_tiled(shape)
            self.assertGreater(len(seen), 4)
            self.assertTrue(all(max(size) <= 128 for size, _ in seen))
            self.assertTrue(torch.allclose(result, latent * 2, atol=1e-4))

    def test_a_picture_the_model_can_draw_stays_whole(self):
        _latent, _result, seen = self.run_tiled((1, 16, 128, 128))
        self.assertEqual(len(seen), 1)

    def test_picture_sized_conditions_are_cut_like_the_picture(self):
        _latent, _result, seen = self.run_tiled(
            (1, 16, 256, 256), concat=torch.rand(1, 1, 256, 256), text=torch.rand(1, 77, 64)
        )
        for size, conditions in seen:
            self.assertEqual(conditions["concat"][-2:], size)
            self.assertEqual(conditions["text"], (1, 77, 64))


class GuideTests(unittest.TestCase):
    """A tile sees its own part of a control image."""

    def tiles(self, height, width, control):
        model = Model()
        RFTiledModel().patch(model, 1152, 128, 1.0)
        seen = []

        def apply_model(latent, _timestep, control):
            # As ComfyUI's models do: each output is taken out of its list.
            seen.append((latent, {name: values.pop() for name, values in control.items()}))
            return latent

        rows = torch.arange(height).float()[:, None].expand(height, width)
        columns = torch.arange(width).float().expand(height, width)
        latent = torch.stack([rows, columns])[None]
        given = {name: [make(latent)] for name, make in control.items()}
        model.wrapper(
            apply_model,
            {"input": latent, "timestep": torch.zeros(1), "c": {"control": given}},
        )
        self.assertTrue(all(len(values) == 1 for values in given.values()))
        self.assertGreater(len(seen), 3)
        return seen

    def test_every_size_of_a_unets_control_is_cut_like_the_tile(self):
        def smaller(factor):
            return lambda latent: latent[..., ::factor, ::factor].clone()

        sizes = {"output": 1, "input": 2, "middle": 4, "deep": 8}
        for shape in ((256, 256), (304, 216), (250, 334)):
            control = {name: smaller(factor) for name, factor in sizes.items()}
            for latent, got in self.tiles(*shape, control):
                for name, factor in sizes.items():
                    wanted = latent[..., ::factor, ::factor]
                    self.assertEqual(got[name].shape, wanted.shape)
                    # At most half of that output's own pixel beside the exact place.
                    self.assertLessEqual(float((got[name] - wanted).abs().max()), factor / 2)

    def test_a_transformers_row_of_tokens_is_cut_too(self):
        def tokens(latent):
            return latent[..., ::2, ::2].flatten(2).transpose(1, 2).clone()

        for latent, got in self.tiles(256, 320, {"input": tokens}):
            self.assertTrue(torch.equal(got["input"], tokens(latent)))

    @unittest.skipUnless(COMFY.is_dir(), "ComfyUI is not installed")
    def test_animas_control_patch_sees_the_part_that_is_drawn(self):
        if str(COMFY) not in sys.path:
            sys.path.insert(0, str(COMFY))
            self.addCleanup(sys.path.remove, str(COMFY))
        import comfy.cli_args

        comfy.cli_args.args.cpu = True
        from comfy.ldm.anima.lllite import AnimaLLLitePatch

        seen = []
        net = SimpleNamespace(
            cond_in_channels=4,
            inpaint_masked_input=False,
            encode_conditioning=lambda image: seen.append(image) or image,
        )
        # A guide with another shape than the picture: ComfyUI fits it centered.
        across = torch.linspace(0, 1, 1600).expand(1024, 1600)
        down = torch.linspace(0, 1, 1024)[:, None].expand(1024, 1600)
        image = torch.stack([across, down, across], -1)[None]
        mask = (across > 0.5).float()[None]
        patch = AnimaLLLitePatch(SimpleNamespace(model=net), image, mask, 1.0, 1.0, 0.0)

        def look(high, wide):
            patch({"x": torch.zeros(1, 16, 1, high, wide),
                   "transformer_options": {"model_patch_data": {}}})  # fmt: skip
            return seen.pop()

        options = {"patches": {"post_input": [patch]}}
        whole = look(128, 128)
        for top, left in ((0, 0), (64, 64), (32, 16)):
            box = left / 128, top / 128, (left + 64) / 128, (top + 64) / 128
            with guides_cut(options, box, 1.0):
                part = look(64, 64)
            area = whole[..., top * 8 : top * 8 + 512, left * 8 : left * 8 + 512]
            self.assertLess(float((part - area)[:, :3].abs().max()), 0.02)
            self.assertLess(float((part - area)[:, 3].abs().mean()), 0.02)
        self.assertIs(patch.image, image)
        self.assertIs(patch.mask, mask)


class SpeedTests(unittest.TestCase):
    def graph(self, cfg=4, **options):
        from ruinedfooocus.features.generation import comfy_templates as ct

        prompt = {
            "1": {"class_type": "UNETLoader", "inputs": {}},
            "2": {
                "class_type": "CLIPTextEncode",
                "inputs": {"clip": ["1", 1], "text": "a fox"},
            },
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["2", 0],
                    "negative": ["2", 0],
                    "latent_image": ["1", 3],
                    "seed": 1,
                    "steps": 30,
                    "cfg": cfg,
                    "denoise": 1,
                },
            },
            "4": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["1", 2]}},
        }
        guidance = {
            "hires_scale": 4,
            "hires_steps": 20,
            "hires_denoise": 0.3,
            "hires_upscale_method": "bislerp",
        }
        ct._use_hires(prompt, guidance, 8, **options)
        return prompt

    def test_a_large_picture_is_refined_with_the_speed_lora(self):
        prompt = self.graph(size=(1024, 768), fast="turbo.safetensors")
        second = prompt["rf:hires-sample"]["inputs"]
        self.assertEqual((second["steps"], second["cfg"]), (4, 1.0))
        self.assertEqual(prompt["rf:hires-tiles"]["inputs"]["model"], ["rf:hires-speed", 0])
        self.assertEqual(prompt["4"]["class_type"], "VAEDecodeTiled")
        # The first pass, which makes the picture, is untouched.
        self.assertEqual(prompt["3"]["inputs"]["steps"], 30)

    def test_the_workflows_installed_speed_lora_is_found(self):
        import sys
        from unittest.mock import patch

        from ruinedfooocus.backends.comfy.workflow_templates import Workflow
        from ruinedfooocus.features.generation import comfy_templates as ct

        flow = Workflow(
            {
                "1": {"class_type": "KSampler", "inputs": {}},
                "2": {"class_type": "Lora", "inputs": {"lora_name": "anima-turbo.safetensors"}},
            }
        )
        for installed, found in (
            (["anima-turbo.safetensors"], "anima-turbo.safetensors"),
            ([], None),
        ):
            folders = SimpleNamespace(get_filename_list=lambda _kind, names=installed: names)
            with (
                patch.object(ct, "workflow", return_value=flow),
                patch.dict(sys.modules, {"folder_paths": folders}),
            ):
                self.assertEqual(ct.speed_lora("anima"), found)

    def test_a_model_without_cfg_takes_few_steps_too(self):
        second = self.graph(cfg=1, size=(1024, 768))["rf:hires-sample"]["inputs"]
        self.assertEqual((second["steps"], second["cfg"]), (4, 1))
        second = self.graph(size=(1024, 768))["rf:hires-sample"]["inputs"]
        self.assertEqual((second["steps"], second["cfg"]), (20, 4))

    def test_a_light_pass_enlarges_the_picture_not_the_latent(self):
        light = self.graph(cfg=1, size=(832, 1216))
        self.assertEqual(light["rf:hires-scale"]["class_type"].removesuffix("Tiled"), "VAEEncode")
        self.assertEqual(light["rf:hires-fit"]["class_type"], "ImageScaleBy")
        usual = self.graph(cfg=4, size=(832, 1216))
        self.assertEqual(usual["rf:hires-scale"]["class_type"], "LatentUpscaleBy")

    def test_a_small_one_keeps_the_chosen_steps(self):
        prompt = self.graph(size=(512, 384), fast="turbo.safetensors")
        second = prompt["rf:hires-sample"]["inputs"]
        self.assertEqual((second["steps"], second["cfg"]), (20, 4))
        self.assertEqual(prompt["4"]["class_type"], "VAEDecode")


if __name__ == "__main__":
    unittest.main()
