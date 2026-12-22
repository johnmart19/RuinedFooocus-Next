"""Small painted areas are repainted on an enlarged crop; control patches fit bigger models."""

import unittest
from unittest import mock

from PIL import Image, ImageDraw

from ruinedfooocus.features.generation import comfy_templates
from ruinedfooocus.features.image_editing import inpaint_zoom, lora_blocks


def painted(size, *boxes):
    mask = Image.new("L", size, 0)
    for box in boxes:
        ImageDraw.Draw(mask).ellipse(box, fill=255)
    return mask


class ZoomTests(unittest.TestCase):
    def test_two_eyes_are_enlarged(self):
        mask = painted((1216, 832), (400, 200, 470, 240), (540, 205, 610, 245))
        box = inpaint_zoom.region(mask, 12, 0.5)
        self.assertTrue(box[0] <= 388 and box[2] >= 622 and box[1] <= 188 and box[3] >= 257)
        width, height = inpaint_zoom.work_size(box)
        self.assertAlmostEqual(width * height / inpaint_zoom.WORK_PIXELS, 1, delta=0.05)
        self.assertEqual((width % 16, height % 16), (0, 0))
        self.assertGreater(width / (box[2] - box[0]), 2)

    def test_a_large_or_missing_area_uses_the_whole_picture(self):
        self.assertIsNone(inpaint_zoom.region(painted((1024, 1024), (100, 100, 900, 900))))
        self.assertIsNone(inpaint_zoom.region(painted((1024, 1024))))

    def test_the_seam_ends_before_the_crop_does(self):
        mask = painted((2000, 2000), (900, 900, 1000, 1000))
        box = inpaint_zoom.region(mask, 0, 0.5)
        seam = inpaint_zoom.seam(mask, box, 0, 8)
        self.assertEqual(seam.size, (box[2] - box[0], box[3] - box[1]))
        self.assertEqual(seam.getpixel((0, 0)), 0)
        self.assertGreater(seam.getpixel((950 - box[0], 950 - box[1])), 250)

    def test_the_result_goes_back_into_the_whole_picture(self):
        files = []

        def stage(image):
            files.append(image)
            return f"{len(files)}.png"

        mask = painted((1024, 1024), (500, 500, 560, 530))
        source = {"mask": mask, "margins": (0, 0, 0, 0), "grow": 8, "denoise": 0.5}
        zoomed = comfy_templates._zoomed(source, Image.new("RGB", mask.size), mask, stage)
        self.assertEqual(files[0].size, zoomed["size"])
        prompt = {"9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0]}}}
        nodes = {}
        comfy_templates._restore_unpainted(prompt, nodes, None, None, zoomed["whole"])
        composite = nodes[prompt["9"]["inputs"]["images"][0]]["inputs"]
        self.assertEqual(composite["destination"], ["rf:whole", 0])
        self.assertEqual((composite["x"], composite["y"]), zoomed["whole"]["box"][:2])


class ControlPatchTests(unittest.TestCase):
    def test_the_patch_is_moved_only_on_a_bigger_model(self):
        header = [f"lllite_dit_blocks_{i}_mlp_layer1.up.weight" for i in range(28)]
        self.assertEqual(lora_blocks.patch_blocks(header), 28)
        for blocks, kind in ((28, "AnimaLLLiteApply"), (40, "RFBlockMappedPatch")):
            prompt = {
                "1": {"class_type": "UNETLoader", "inputs": {}},
                "2": {"class_type": "ModelPatchLoader", "inputs": {"name": "a.safetensors"}},
                "3": {
                    "class_type": "AnimaLLLiteApply",
                    "inputs": {"model": ["1", 0], "model_patch": ["2", 0]},
                },
            }
            folders = mock.Mock(get_full_path=lambda *_: "a.safetensors")
            with (
                mock.patch.dict("sys.modules", {"folder_paths": folders}),
                mock.patch.object(comfy_templates, "_loaded_model_blocks", return_value=blocks),
                mock.patch(
                    "ruinedfooocus.features.models.model_identity.cached_safetensors_header",
                    return_value=header,
                ),
            ):
                comfy_templates._map_control_patches(prompt, "1")
            self.assertEqual(prompt["3"]["class_type"], kind)

    def test_blocks_the_patch_does_not_know_stay_unchanged(self):
        from ruinedfooocus.backends.comfy.rf_nodes import _MappedPatch

        seen = []

        def attention(q, k, v, pe=None, attn_mask=None, extra_options=None):
            seen.append(extra_options["block_index"])
            return {"q": q + 1, "k": k, "v": v}

        patch = _MappedPatch(attention, {3: 2})
        self.assertEqual(patch(1, 1, 1, extra_options={"block_index": 3})["q"], 2)
        self.assertEqual(patch(1, 1, 1, extra_options={"block_index": 2})["q"], 1)
        self.assertEqual(seen, [2])

        mlp = _MappedPatch(lambda state: {**state, "x": state["x"] + 1}, {3: 2})
        state = {"x": 1, "transformer_options": {"block_index": 3}}
        self.assertEqual(mlp(state), {"x": 2, "transformer_options": {"block_index": 3}})


if __name__ == "__main__":
    unittest.main()
