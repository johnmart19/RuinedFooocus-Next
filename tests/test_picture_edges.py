"""Transparent edges stay clean, smaller pictures get no moiré, strips and masks do not fail."""

from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

from ruinedfooocus.features.image_processing import still_image_utilities as tools


def run(kind, image, **options):
    data = {"controlnet": {"type": kind}, "input_image": image, **options}
    data, _ = tools.capture_assets(data, None)
    return np.asarray(tools.process(None, data, None, lambda: None)[0]).astype(int)


def transform(image, **options):
    return run("image-transform", image, **{f"transform_{k}": v for k, v in options.items()})


class PictureEdgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        comfy = str(Path(__file__).resolve().parents[1] / "repositories/ComfyUI")
        if comfy not in sys.path:
            sys.path.insert(0, comfy)
        from comfy.cli_args import args

        args.cpu = True
        y, x = np.mgrid[:128, :128]
        pixels = np.zeros((128, 128, 4), np.uint8)
        pixels[(x - 64) ** 2 + (y - 64) ** 2 < 40**2] = (255, 0, 0, 255)
        cls.disc = Image.fromarray(pixels)
        cls.photo = Image.fromarray(
            np.random.default_rng(0).integers(0, 256, (48, 64, 3), np.uint8)
        )

    def test_a_cutout_has_no_dark_edge(self):
        results = {
            "straighten": transform(self.disc, operation="straighten", angle=7.0),
            "blur": run("image-blur", self.disc, filter_radius=10, filter_sigma=5.0),
            "sharpen": run("image-sharpen", self.disc, filter_radius=3),
            "denoise": run("glsl-effect", self.disc, shader_effect="denoise"),
            "rcas": run("glsl-effect", self.disc, shader_effect="rcas-sharpen"),
        }
        for size in (57, 300):
            for method in ("bicubic", "bilinear", "area"):
                results[f"{method} {size}"] = transform(
                    self.disc, width=size, height=size, interpolation=method
                )
        results["fsr"] = transform(
            self.disc, width=256, height=256, interpolation="amd-fsr", fsr_version="fsr1"
        )
        for name, result in results.items():
            with self.subTest(name):
                seen = result[result[..., 3] > 8]
                self.assertGreater(len(seen), 1000)
                self.assertGreaterEqual(seen[:, 0].min(), 250)
                self.assertLessEqual(seen[:, 1:3].max(), 5)

    def test_opaque_enlargements_are_comfyui_s_own(self):
        import torch
        from comfy.utils import common_upscale

        source = np.asarray(self.photo.convert("RGBA"), np.float32) / 255
        tensor = torch.from_numpy(source)[None].movedim(-1, 1)
        for method in ("bicubic", "bilinear", "area", "nearest-exact"):
            for fit, crop in (("stretch", "disabled"), ("center-crop", "center")):
                native = common_upscale(tensor, 100, 90, method, crop)[0].movedim(0, -1).numpy()
                expected = (np.clip(native, 0, 1) * 255).round().astype(np.uint8)
                result = transform(self.photo, width=100, height=90, interpolation=method, fit=fit)
                np.testing.assert_array_equal(result, expected)

    def test_a_smaller_picture_has_no_moire(self):
        y, x = np.mgrid[:512, :512] - 256.0
        rings = (127.5 + 127.5 * np.cos((x**2 + y**2) * np.pi / 1024)).astype(np.uint8)
        picture = Image.fromarray(rings).convert("RGB")
        best = np.asarray(picture.resize((128, 128), Image.Resampling.LANCZOS)).astype(float)
        for method in ("bicubic", "bilinear"):
            result = transform(picture, width=128, height=128, interpolation=method)[..., :3]
            self.assertLess(np.sqrt(((result - best) ** 2).mean()), 15)

    def test_morphology_is_comfyui_s_own_at_any_size(self):
        import torch
        from comfy_extras.nodes_morphology import Morphology

        from ruinedfooocus.features.image_processing import image_color_tools as color

        pixels = np.asarray(self.photo, np.float32) / 255
        for operation in color.MORPHOLOGY_OPERATIONS:
            for size in (3, 4, 9, 12):
                with self.subTest(operation=operation, size=size):
                    native = Morphology.execute(torch.from_numpy(pixels)[None], operation, size)
                    np.testing.assert_allclose(
                        color.morphology(pixels, operation, size),
                        native.result[0][0].numpy(),
                        atol=1e-6,
                    )
        large = Image.new("RGB", (2048, 2048), (9, 9, 9))
        large.putpixel((1000, 1000), (255, 255, 255))
        result = run(
            "image-color",
            large,
            color_operation="morphology",
            color_morphology_operation="dilate",
            color_morphology_kernel=99,
        )
        self.assertEqual(int((result[..., 0] == 255).sum()), 99 * 99)

    def test_a_grown_mask_is_comfyui_s_own(self):
        import torch
        from comfy_extras.nodes_mask import GrowMask

        from ruinedfooocus.features.image_processing.image_mask_tools import grow

        random = np.random.default_rng(1).random((61, 97), np.float32) ** 20
        mask = torch.from_numpy(random)[None]
        for expand in (0, 1, -1, 40, -5):
            for tapered in (True, False):
                with self.subTest(expand=expand, tapered=tapered):
                    native = GrowMask.execute(mask, expand, tapered).result[0]
                    self.assertTrue(torch.equal(grow(mask, expand, tapered, lambda: None), native))

    def test_noise_reduction_and_auto_contrast_read_the_right_values(self):
        import torch

        from ruinedfooocus.features.image_processing import image_effect_cpu as effects

        pixels = torch.rand(1, 33, 41, 3, generator=torch.Generator().manual_seed(2))
        median = effects.median3(pixels)
        block = pixels[0, 9:12, 4:7].reshape(9, 3)
        self.assertTrue(torch.equal(median[0, 10, 5], block.median(dim=0).values))
        corner = pixels[0, [0, 0, 1, 0, 0, 1, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1, 1, 1]]
        self.assertTrue(torch.equal(median[0, 0, 0], corner.median(dim=0).values))
        red = pixels[..., 0].flatten().sort().values
        low, high = effects.channel_ranges(pixels)
        self.assertEqual(low[0], float(red[int(len(red) * 0.005)]))
        self.assertEqual(high[0], float(red[int(len(red) * 0.995)]))

    def test_a_long_strip_is_cropped_to_its_middle(self):
        strip = Image.new("RGB", (3000, 1), (5, 6, 7))
        result = transform(strip, width=50, height=50, fit="center-crop")
        self.assertEqual(result.shape, (50, 50, 4))
        self.assertEqual(result[25, 25].tolist(), [5, 6, 7, 255])
        reference = Image.new("RGB", (3000, 1), (9, 9, 9))
        square = self.photo.resize((50, 50))
        blended = run("image-color", square, color_operation="blend", color_reference=reference)
        self.assertEqual(blended.shape, (50, 50, 4))


class ComposeTests(unittest.TestCase):
    def compose(self, base, overlay, **options):
        from ruinedfooocus.features.image_processing import image_composition

        data = {"composition_images": [base, overlay], "composition_mask": None, **options}
        data = image_composition.capture(data, "image-composite")
        return np.asarray(image_composition.process(data, lambda: None)).astype(int)

    def test_a_masked_cutout_leaves_the_base_whole(self):
        base = Image.new("RGB", (64, 64), (0, 0, 200))
        cutout = Image.new("RGBA", (64, 64))
        cutout.paste((255, 0, 0, 255), (16, 16, 48, 48))
        mask = Image.new("L", (64, 64), 0)
        mask.paste(255, (0, 0, 32, 64))
        result = self.compose(base, cutout, composition_mode="masked", composition_mask=mask)
        self.assertEqual(result[..., 3].min(), 255)
        self.assertEqual(result[20, 20].tolist(), [255, 0, 0, 255])
        for place in ((2, 2), (20, 40)):  # a hole of the cutout, and outside the mask
            self.assertEqual(result[place].tolist(), [0, 0, 200, 255])

    def test_an_overlay_thinner_than_a_pixel_is_placed(self):
        overlay = Image.new("RGB", (300, 10), (255, 0, 0))
        result = self.compose(Image.new("RGB", (100, 100)), overlay, composition_x=99)
        self.assertEqual(int((result[..., 0] > 200).sum()), 1)


if __name__ == "__main__":
    unittest.main()
