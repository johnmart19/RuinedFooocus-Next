"""Pictures whose edges meet: the model and the VAE of every pass wrap around."""

import copy
import unittest

from ruinedfooocus.features.generation import comfy_templates as ct

GRAPH = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m"}},
    "2": {"class_type": "VAELoader", "inputs": {"vae_name": "v"}},
    "3": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "cfg": 1}},
    "4": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["3", 0]}},
    "5": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0]}},
    "6": {"class_type": "VAEDecode", "inputs": {"samples": ["4", 0], "vae": ["2", 0]}},
    "rf:faces": {"class_type": "RFFaceDetail", "inputs": {"model": ["1", 0], "vae": ["2", 0]}},
}


class SeamlessTests(unittest.TestCase):
    def test_the_drawing_passes_wrap_and_faces_do_not(self):
        graph = copy.deepcopy(GRAPH)
        ct._use_seamless(graph, "x", "Krea2")
        model = graph[graph["3"]["inputs"]["model"][0]]
        vae = graph[graph["6"]["inputs"]["vae"][0]]
        self.assertEqual(model["class_type"], "SeamlessTiling")
        self.assertEqual(vae["class_type"], "SeamlessTilingVAE")
        for node, name, link in ((model, "model", ["1", 0]), (vae, "vae", ["2", 0])):
            self.assertEqual(node["inputs"], {name: link, "tile_x": True, "tile_y": False})
        for key in ("5", "rf:faces"):
            self.assertEqual(graph[key], GRAPH[key])

    def test_a_model_that_cannot_wrap_says_so(self):
        with self.assertRaisesRegex(ValueError, "repeating patterns"):
            ct._use_seamless(copy.deepcopy(GRAPH), "both", "SDXL")

    def test_every_class_named_is_one_of_comfyuis(self):
        import re
        from pathlib import Path

        source = Path(__file__).resolve().parents[1] / "repositories/ComfyUI/comfy"
        if not source.is_dir():
            self.skipTest("ComfyUI is not installed")
        text = (source / "supported_models.py").read_text(encoding="utf-8")
        known = set(re.findall(r"^class (\w+)\(", text, re.M))
        self.assertEqual(ct.SEAMLESS_CLASSES - known, set())


if __name__ == "__main__":
    unittest.main()
