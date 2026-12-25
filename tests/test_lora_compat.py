"""LoRA fit: read from the files (ComfyUI key map, else layer names, else base model)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from ruinedfooocus.features.models import lora_compat


def _write(path, names, metadata=None):
    save_file({name: torch.zeros(1) for name in names}, str(path), metadata=metadata)
    return path


class LoraFitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.model = _write(
            self.tmp / "model.safetensors",
            [f"model.diffusion_model.blocks.{i}.attn.qkv.weight" for i in range(4)],
        )
        # ComfyUI cannot build this model from its header: the layer names decide.
        patcher = patch.object(lora_compat, "_key_map", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)
        lora_compat._layer_names.cache_clear()

    def test_a_lora_for_the_model_layers_fits(self):
        lora = _write(
            self.tmp / "fits.safetensors",
            [f"diffusion_model.blocks.{i}.attn.qkv.lora_A.weight" for i in range(4)],
        )
        self.assertEqual(lora_compat.fit(self.model, lora), lora_compat.FITS)

    def test_peft_names_fit_too(self):
        lora = _write(
            self.tmp / "peft.safetensors",
            [f"base_model.model.blocks.{i}.attn.qkv.lora_B.weight" for i in range(4)],
        )
        self.assertEqual(lora_compat.fit(self.model, lora), lora_compat.FITS)

    def test_a_map_without_the_weights_comfyui_loads_later_does_not_refuse(self):
        lora = _write(
            self.tmp / "kohya.safetensors",
            [f"lora_unet_blocks_{i}_attn_qkv.lora_down.weight" for i in range(4)],
        )
        anima = _write(
            self.tmp / "anima.safetensors", [f"net.blocks.{i}.attn.qkv.weight" for i in range(4)]
        )
        with patch.object(lora_compat, "_key_map", return_value=frozenset({"add_embedding"})):
            self.assertEqual(lora_compat.fit(self.model, lora), lora_compat.FITS)
            self.assertEqual(lora_compat.fit(anima, lora), lora_compat.FITS)

    def test_an_adapter_kept_in_several_parts_fits_too(self):
        for name, parts in (
            ("lokr", ("lokr_w1", "lokr_w2_a", "lokr_w2_b", "alpha")),
            ("loha", ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b", "hada_t1", "hada_t2")),
            ("glora", ("a1.weight", "a2.weight", "b1.weight", "b2.weight")),
            ("oft", ("oft_blocks", "rescale")),
        ):
            lora = _write(
                self.tmp / f"{name}.safetensors",
                [f"lora_unet_blocks_{i}_attn_qkv.{part}" for i in range(4) for part in parts],
            )
            self.assertEqual(lora_compat.fit(self.model, lora), lora_compat.FITS, name)

    def test_a_lora_for_other_layers_does_not(self):
        lora = _write(
            self.tmp / "other.safetensors",
            [f"diffusion_model.single_blocks.{i}.linear1.lora_A.weight" for i in range(4)],
        )
        self.assertEqual(lora_compat.fit(self.model, lora), lora_compat.NO)

    def test_a_text_encoder_lora_falls_back_to_its_base_model(self):
        lora = _write(self.tmp / "te.safetensors", ["lora_te_layers_0_mlp.lora_up.weight"])
        self.assertEqual(lora_compat.fit(self.model, lora), lora_compat.UNKNOWN)
        with patch(
            "ruinedfooocus.features.models.popular_models.supported_family", return_value="Anima"
        ):
            self.assertEqual(
                lora_compat.fit(
                    self.model, lora, checkpoint_class="Anima", lora_metadata={"baseModel": "Anima"}
                ),
                lora_compat.FITS,
            )


class TurboLoraTests(unittest.TestCase):
    def test_the_workflows_own_speed_lora_is_not_applied_twice(self):
        from ruinedfooocus.features.generation.comfy_templates import _without_loaded

        prompt = {
            "1": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "a/x-turbo-v1.sft"}},
            "2": {"class_type": "KSampler", "inputs": {"steps": 8}},
        }
        own, turbo = {"name": "hanfu.sft", "weight": 0.8}, {"name": "X-Turbo-v1.sft", "weight": 1}
        self.assertEqual(_without_loaded(prompt, [own, turbo]), [own])
        self.assertEqual(_without_loaded(prompt, None), [])


class FamilyNameTests(unittest.TestCase):
    def test_civitais_ideogram_names_are_known(self):
        from ruinedfooocus.features.models.popular_models import supported_family

        for name in ("Ideogram", "Ideogram 4.0", "Ideogram 4.6"):
            self.assertEqual(supported_family(name), "Ideogram4")


if __name__ == "__main__":
    unittest.main()
