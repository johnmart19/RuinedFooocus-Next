"""The Editor keeps what its source is: rotation, 16-bit and EXR samples, color profiles."""

import base64
import io
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageCms

from ruinedfooocus.core.paths import APP_ROOT
from ruinedfooocus.features.gallery.editor_session import EditorSessionStore
from ruinedfooocus.features.gallery.editing_workflow import working_image
from ruinedfooocus.features.image_processing import still_image_utilities as tools
from ruinedfooocus.features.image_processing import source_precision as precision
from ruinedfooocus.features.image_processing.native_image_formats import read_image, write_image

OWNER = ("test",)
EXR = {"output_format": "exr", "output_bit_depth": "32-bit float", "output_color_space": "linear"}


def display_p3():
    """An sRGB profile with the primaries of Display P3."""
    raw = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    count = struct.unpack(">I", raw[128:132])[0]
    places = {
        bytes(raw[132 + 12 * i : 136 + 12 * i]): struct.unpack(
            ">I", raw[136 + 12 * i : 140 + 12 * i]
        )[0]
        for i in range(count)
    }
    for tag, values in {
        b"rXYZ": (0.51512, 0.24120, -0.00105),
        b"gXYZ": (0.29198, 0.69225, 0.04189),
        b"bXYZ": (0.15710, 0.06657, 0.78407),
    }.items():
        place = places[tag] + 8
        raw[place : place + 12] = struct.pack(">3i", *(round(value * 65536) for value in values))
    # Another name of the same length: the tools tell sRGB by its description.
    return (
        bytes(raw)
        .replace(b"sRGB", b"P3  ")
        .replace("sRGB".encode("utf-16-be"), "P3  ".encode("utf-16-be"))
    )


class EditorSourceTests(unittest.TestCase):
    def setUp(self):
        comfy = str(APP_ROOT / "repositories/ComfyUI")
        if comfy not in sys.path:
            sys.path.insert(0, comfy)
        from comfy.cli_args import args

        args.cpu = True
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.store = EditorSessionStore(self.root / "editor-sessions")
        self.store.root.mkdir()
        rng = np.random.default_rng(1)
        self.deep = (rng.random((24, 40, 3)) * 65535).astype(np.uint16)

        import ruinedfooocus.app.state as shared
        from ruinedfooocus.server.routes import editor

        self.editor = editor
        for patcher in (
            patch.dict(shared.path_manager.model_paths, {"temp_outputs_path": self.root / "out"}),
            patch.dict(shared.shared_cache, {"browser": None}),
            patch.object(editor, "current_request_owner", return_value=OWNER),
            patch(
                "ruinedfooocus.features.gallery.editor_session.default_store",
                return_value=self.store,
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def files(self):
        """A 16-bit PNG and an EXR of the same size."""
        png, exr = self.root / "deep.png", self.root / "deep.exr"
        write_image(png, self.deep, precision.PNG16)
        write_image(exr, self.deep.astype("float32") / 65535, EXR)
        return png, exr

    def photo(self):
        """A portrait phone photo: stored lying down, with an EXIF rotation."""
        exif = Image.Exif()
        exif[274] = 6
        path = self.root / "фото.jpg"
        Image.fromarray((self.deep >> 8).astype(np.uint8)).save(path, exif=exif)
        return path

    def open(self, path):
        return self.store.start(path, owner=OWNER)

    def saved(self, snap):
        return Path(self.editor.editor_save_to_gallery(snap.session_id, None)["path"])

    def paint(self, snap, canvas):
        buffer = io.BytesIO()
        canvas.save(buffer, format="PNG")
        payload = SimpleNamespace(
            image_data=base64.b64encode(buffer.getvalue()).decode(), save_to_gallery=True
        )
        self.editor.editor_apply_paint(snap.session_id, payload, None)
        return self.store.snapshot(snap.session_id, owner=OWNER).current

    def adjust(self, path, action="image-transform", **options):
        frame = self.open(path).current.frame
        data = {"controlnet": {"type": action}, "input_image": path, **options}
        data.update(precision.output_for(action, options, path, frame))
        data, _ = tools.capture_assets(data, None)
        return np.asarray(tools.process(None, data, None, lambda: None)[0]), data

    def test_a_phone_photo_is_saved_and_masked_upright(self):
        from ruinedfooocus.app import api_runtime

        snap = self.open(self.photo())
        self.assertEqual(snap.current.frame.size, (24, 40))
        with Image.open(self.saved(snap)) as saved:
            self.assertEqual(saved.size, (24, 40))
        strokes = Image.new("RGBA", (24, 40))
        strokes.paste((255,) * 4, (0, 0, 24, 5))
        buffer = io.BytesIO()
        strokes.save(buffer, format="PNG")
        from ruinedfooocus.server.schemas import EditorRunRequest

        run = EditorRunRequest(
            action="image-mask",
            mask_data=base64.b64encode(buffer.getvalue()).decode(),
            options={"mask_operation": "invert"},
        )
        seen = {}

        def submitted(payload, *_args, **_kwargs):
            seen.update(payload)
            raise ValueError("enough")

        with patch.object(api_runtime, "images", side_effect=submitted):
            with self.assertRaisesRegex(Exception, "enough"):
                self.editor.editor_run_action(snap.session_id, run, None)
        mask = self.store.artifact(snap.session_id, seen["editor_context"]["mask_id"], owner=OWNER)
        with Image.open(mask.path) as image:
            self.assertEqual((image.size, image.getbbox()), ((24, 40), (0, 0, 24, 5)))

    def test_every_format_opens_saves_and_has_a_histogram(self):
        plain = Image.fromarray((self.deep >> 8).astype(np.uint8))
        for name, image in (
            ("cmyk.jpg", plain.convert("CMYK")),
            ("float.tif", plain.convert("F")),
            ("gray16.png", Image.fromarray(self.deep[..., 0])),
            ("palette.png", plain.quantize(16)),
        ):
            image.save(self.root / name)
        for path in (*sorted(self.root.glob("*.*")), *self.files()):
            with self.subTest(path=path.name):
                snap = self.open(path)
                self.assertTrue(self.saved(snap).is_file())
                self.assertIn("bins", self.editor.editor_histogram(snap.session_id, None))

    def test_black_and_white_and_big_endian_pictures_open(self):
        scan = self.root / "scan.png"
        Image.new("1", (40, 24), 1).save(scan)
        self.assertEqual(working_image(scan)[0].getpixel((3, 3)), (255, 255, 255, 255))
        gray = self.deep[..., 0]
        other = Image.frombytes("I;16B", (40, 24), gray.astype(">u2").tobytes())
        other.save(self.root / "gray.tif")
        shown = np.asarray(working_image(self.root / "gray.tif")[0])[..., 0]
        np.testing.assert_array_equal(shown, (gray / 257).round().astype(np.uint8))

    def test_a_result_records_the_comfyui_that_made_it(self):
        from ruinedfooocus.packaging import native_sources

        data = {"controlnet": {"type": "image-blur"}, "input_image": Image.new("RGB", (9, 9))}
        with patch.dict(native_sources._active, {"ComfyUI": "a" * 40}):
            data, _ = tools.capture_assets(data, None)
            tools.process(None, data, None, lambda: None)
        self.assertEqual(data["image_utility_source"]["native_revision"], "a" * 40)

    def test_saving_a_precise_picture_keeps_every_sample(self):
        for path in self.files():
            saved = self.saved(self.open(path))
            np.testing.assert_array_equal(read_image(saved).pixels, read_image(path).pixels)

    def test_paint_changes_only_what_is_painted(self):
        for path in self.files():
            with self.subTest(path=path.name):
                before = read_image(path)
                with Image.open(self.shown(path)) as shown:
                    canvas = shown.convert("RGB")
                canvas.paste((255, 0, 0), (0, 0, 10, 24))
                current = self.paint(self.open(path), canvas)
                after = read_image(current.path)
                self.assertEqual(current.frame.dtype, str(before.pixels.dtype))
                self.assertEqual(after.color_space, before.color_space)
                np.testing.assert_array_equal(after.pixels[:, 10:], before.pixels[:, 10:])
                red = after.pixels[:, :10].astype(float).reshape(-1, 3)
                self.assertGreater(red[:, 0].min(), 0.99 * red.max())
                self.assertLess(red[:, 1:].max(), 0.01 * red.max())

    def shown(self, path):
        from ruinedfooocus.features.image_processing.native_image_formats import display_image

        return display_image(path, self.root / "cache")

    def test_adjustments_keep_16_bits_and_exr(self):
        png, exr = self.files()
        for path in (png, exr):
            source = np.asarray(read_image(path).pixels, np.float32)
            source /= 65535 if path is png else 1
            flipped, data = self.adjust(path, transform_operation="flip")
            np.testing.assert_allclose(flipped, source[:, ::-1], atol=1e-6)
            self.assertEqual(data["output_format"], "png" if path is png else "exr")
            for action, options in (
                ("image-color", {"color_operation": "quantize"}),
                ("image-color", {"color_operation": "text-overlay", "color_text": "Hi"}),
                ("image-color", {"color_operation": "transfer", "color_reference": path}),
                ("image-color", {"color_operation": "morphology"}),
                ("image-mask", {"mask_operation": "channel", "mask_channel": "red"}),
            ):
                with self.subTest(path=path.name, options=options):
                    result, _ = self.adjust(path, action, **options)
                    self.assertEqual(result.shape[:2], (24, 40))
        _, data = self.adjust(self.photo(), "image-color", color_operation="sdr-to-hdr")
        self.assertEqual((data["output_format"], data["output_color_space"]), ("exr", "HDR"))

    def test_a_display_p3_picture_keeps_its_colors(self):
        path = self.root / "p3.png"
        Image.new("RGB", (8, 8), (200, 60, 40)).save(path, icc_profile=display_p3())
        right = np.asarray(working_image(path)[0])[0, 0]
        self.assertGreater(right[0], 210)
        result, _ = self.adjust(path, transform_operation="flip")
        np.testing.assert_array_equal(result[0, 0], right)
        inline = Image.open(io.BytesIO(base64.b64decode(self.editor._inline_file(path))))
        self.assertEqual(inline.getpixel((0, 0)), tuple(right))

    def test_an_srgb_profile_changes_no_pixel(self):
        path = self.root / "srgb.png"
        pixels = (self.deep >> 8).astype(np.uint8)
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        Image.fromarray(pixels).save(path, icc_profile=profile)
        result, _ = self.adjust(path, transform_operation="flip")
        np.testing.assert_array_equal(result[..., :3], pixels[:, ::-1])

    def test_a_segmentation_that_found_nothing_says_so(self):
        from contextlib import nullcontext
        import json

        import torch
        from PIL.PngImagePlugin import PngInfo

        from ruinedfooocus.features.generation import image_preparation
        from ruinedfooocus.features.image_processing import native_vision, sam_prompts

        for value, notice in ((0.0, True), (1.0, False)):
            data = {
                "controlnet": {"type": "segment"},
                "native_vision_model": "sam.safetensors",
                "input_image": Image.new("RGB", (16, 16), (9, 9, 9)),
            }
            owner = SimpleNamespace(_native_vision=((1, 2), "segment", object(), None))
            with (
                patch.object(native_vision, "file_signature", return_value=(1, 2)),
                patch.object(native_vision, "validate_model", return_value="SAM31"),
                patch.object(
                    image_preparation, "prepared_asset", return_value=nullcontext(Path("sam"))
                ),
                patch.object(
                    sam_prompts, "detect", return_value=(torch.full((1, 16, 16), value), [])
                ),
            ):
                result = native_vision.process(owner, data, None, lambda: None)
            info = PngInfo()
            info.add_text(
                "parameters", json.dumps({"native_vision_source": data["native_vision_source"]})
            )
            result.save(self.root / "found.png", pnginfo=info)
            answer = self.editor._empty_vision_notice("segment", [self.root / "found.png"])
            self.assertEqual(answer is not None, notice)


class FsrBuildTests(unittest.TestCase):
    def test_the_build_script_reads_its_folders_as_utf_8(self):
        from ruinedfooocus.backends.amd_fsr import runtime

        with tempfile.TemporaryDirectory() as folder:
            sdk, seen = Path(folder, "Иван"), []
            for name in (
                "signedbin/amd_fidelityfx_loader_dx12.lib",
                *("signedbin/" + name for name in runtime.DLLS),
                "api/include/ffx_api.h",
            ):
                path = sdk / "Kits/FidelityFX" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            def build(command, cwd, **_options):
                seen.append(Path(command[-1]).read_text(encoding="utf-8"))
                Path(cwd, runtime.HELPER).touch()
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(runtime.subprocess, "run", side_effect=build):
                runtime.build(sdk, Path(folder, "out"), script=Path("vcvars64.bat"))
            self.assertIn("Иван", seen[0])
            self.assertLess(seen[0].index("chcp 65001"), seen[0].index("Иван"))


class SamPresenceTests(unittest.TestCase):
    def test_a_thing_that_is_not_in_the_picture_is_not_found(self):
        import torch

        from ruinedfooocus.features.image_processing.sam_prompts import _weigh_by_presence

        scores = torch.logit(torch.tensor([[0.9, 0.66]]))
        for presence, expected in ((0.99, [True, True]), (0.02, [False, False])):
            results = {"scores": scores, "presence": torch.logit(torch.tensor([[presence]]))}
            weighed = _weigh_by_presence(None, None, results)["scores"].sigmoid()
            self.assertEqual((weighed > 0.5).tolist(), [expected])
        self.assertIsNone(_weigh_by_presence(None, None, {"scores": scores, "presence": None}))


if __name__ == "__main__":
    unittest.main()
