"""Pictures beyond a model's size are refined in overlapping, blended tiles."""

from types import SimpleNamespace
import unittest

import torch

from ruinedfooocus.backends.comfy.rf_nodes import RFTiledModel, tile_starts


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
