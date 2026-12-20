"""LoRAs trained on Anima's 28-block base run on its 40/52-block models."""

import unittest

from ruinedfooocus.features.image_editing import lora_blocks as lb


class BlockMapTests(unittest.TestCase):
    def test_counts_and_maps(self):
        model = [f"net.blocks.{i}.self_attn.q_proj.weight" for i in range(40)]
        lora = [f"lora_unet_blocks_{i}_self_attn_q_proj.lokr_w1" for i in range(28)]
        self.assertEqual((lb.model_blocks(model), lb.lora_blocks(lora)), (40, 28))
        self.assertEqual(lb.block_map(28, 40)[2], 3)
        self.assertEqual(lb.block_map(28, 40)[27], 39)
        self.assertIsNone(lb.block_map(28, 28))
        self.assertIsNone(lb.block_map(28, 30))  # No published map: unchanged.
        # SDXL's input_blocks are not transformer blocks.
        self.assertEqual(lb.model_blocks(["model.diffusion_model.input_blocks.1.0.x"]), 0)

    def test_40_to_52_skips_the_inserted_positions(self):
        mapping = lb.block_map(40, 52)
        self.assertEqual(len(set(mapping.values())), 40)
        self.assertTrue(set(mapping.values()).isdisjoint(lb.INSERTED_52))
        self.assertEqual(lb.block_map(28, 52)[2], mapping[3])

    def test_remap_moves_only_block_indices(self):
        state = {
            "lora_unet_blocks_2_cross_attn_q_proj.lokr_w1": 1,
            "diffusion_model.blocks.5.mlp.layer1.lora_A.weight": 2,
            "lora_te_layers_2_mlp_down_proj.lora_down.weight": 3,
            "llm_adapter.blocks.2.x.lora_A.weight": 4,
        }
        out = lb.remap(state, lb.MAP_28_TO_40)
        self.assertIn("lora_unet_blocks_3_cross_attn_q_proj.lokr_w1", out)
        self.assertIn("diffusion_model.blocks.7.mlp.layer1.lora_A.weight", out)
        self.assertIn("lora_te_layers_2_mlp_down_proj.lora_down.weight", out)
        self.assertIn("llm_adapter.blocks.2.x.lora_A.weight", out)
        self.assertEqual(len(out), 4)


class NodeRegistrationTests(unittest.TestCase):
    def test_every_rf_node_has_a_display_name(self):
        from ruinedfooocus.backends.comfy import rf_nodes

        self.assertEqual(
            set(rf_nodes.NODE_CLASS_MAPPINGS), set(rf_nodes.NODE_DISPLAY_NAME_MAPPINGS)
        )


if __name__ == "__main__":
    unittest.main()
