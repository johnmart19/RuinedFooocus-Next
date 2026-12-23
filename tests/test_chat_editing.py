"""Chat edits, upscales and reviews the picture of its own conversation."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class ConversationImageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.outputs = self.root / "outputs"
        self.outputs.mkdir()
        self.manager = SimpleNamespace(model_paths={"temp_outputs_path": str(self.outputs)})

    def picture(self, folder, name):
        path = folder / name
        path.write_bytes(b"png")
        return path

    def find(self, history, attached=None):
        from ruinedfooocus.server.routes.chat import _conversation_image

        return _conversation_image(history, attached, self.manager)

    def test_a_video_finds_the_picture_of_the_chat_without_the_image_switch(self):
        from ruinedfooocus.server.routes import chat

        with patch.object(chat, "_conversation_image", return_value=Path("dragon.png")):
            for tools in (["video"], ["3d", "audio"]):
                self.assertEqual(chat._media_picture(tools, [], [], None), "dragon.png")
            for tools in (["audio"], [], None):
                self.assertIsNone(chat._media_picture(tools, [], [], None))
        with patch.object(chat, "_conversation_image", return_value=None):
            self.assertIsNone(chat._media_picture(["video"], [], [], None))

    def test_an_attached_picture_comes_first(self):
        attached = self.picture(self.root, "upload.png")
        self.assertEqual(self.find([], [attached]), attached)

    def test_the_latest_image_chat_showed_is_used(self):
        first = self.picture(self.outputs, "a.png")
        second = self.picture(self.outputs, "b.png")
        history = [
            {"role": "assistant", "content": f"![Image](/api/v1/media/file?path={first})"},
            {"role": "user", "content": "nice"},
            {"role": "assistant", "content": f"*x*\n\n![Image](/api/v1/media/file?path={second})"},
        ]
        self.assertEqual(self.find(history), second.resolve())

    def test_a_path_outside_rf_outputs_is_ignored(self):
        outside = self.picture(self.root, "secret.png")
        history = [{"role": "assistant", "content": f"![Image](/api/v1/media/file?path={outside})"}]
        self.assertIsNone(self.find(history))
        # A user turn never selects an image.
        inside = self.picture(self.outputs, "c.png")
        history = [{"role": "user", "content": f"![Image](/api/v1/media/file?path={inside})"}]
        self.assertIsNone(self.find(history))


class EditFrameTests(unittest.TestCase):
    def step(self, action="prompt-edit", size=(2048, 2048)):
        return SimpleNamespace(
            action=action, parameters={"target_width": size[0], "target_height": size[1]}
        )

    def test_a_template_sized_edit_is_resampled_to_its_source_frame(self):
        from PIL import Image

        from ruinedfooocus.features.image_editing.image_workflows import _fit_edit_frame

        made = Image.new("RGB", (1024, 1024), "blue")
        self.assertEqual(_fit_edit_frame(self.step(), made).size, (2048, 2048))
        # Another aspect is not stretched: the frame check refuses it as before.
        wide = Image.new("RGB", (1344, 768))
        self.assertEqual(_fit_edit_frame(self.step(), wide).size, (1344, 768))
        # Other workflow steps keep their exact output.
        self.assertEqual(_fit_edit_frame(self.step("upscale"), made).size, (1024, 1024))


class ChatUpscalerTests(unittest.TestCase):
    def test_an_installed_upscaler_is_used_when_create_has_none(self):
        from ruinedfooocus.features.generation import automatic_upscale

        manager = SimpleNamespace(upscaler_filenames=["RealESRGAN_x2plus.pth"])
        state = SimpleNamespace(path_manager=manager)
        with patch.dict("sys.modules", {"ruinedfooocus.app.state": state}):
            self.assertEqual(automatic_upscale.chat_upscaler("Off"), "2× General (RealESRGAN)")
            self.assertEqual(automatic_upscale.chat_upscaler("4× UltraSharp"), "4× UltraSharp")
        state.path_manager = SimpleNamespace(upscaler_filenames=[])
        with patch.dict("sys.modules", {"ruinedfooocus.app.state": state}):
            self.assertIsNone(automatic_upscale.chat_upscaler(None))


class ChatStaysLoadedTests(unittest.TestCase):
    def test_a_small_job_keeps_the_chat_model_and_a_big_one_unloads_it(self):
        from ruinedfooocus.app import api_runtime, resource_monitor

        pipeline = SimpleNamespace(llm=object())
        upscale = SimpleNamespace(name="process_image", arguments={"operation": "upscale"})
        edit = SimpleNamespace(name="edit_image", arguments={"operation": "edit"})

        def free(gib):
            return {"vram": {"free": int(gib * 1024**3)}}

        with patch.object(resource_monitor, "sample", return_value=free(6)):
            self.assertTrue(api_runtime._chat_fits_beside(upscale, {}, pipeline))
            with patch.object(api_runtime, "_image_job_bytes", return_value=20 * 1024**3):
                self.assertFalse(api_runtime._chat_fits_beside(edit, {}, pipeline))
        # An upscale needs about 1.1 GiB (its tiles shrink when memory is short): it
        # runs beside Qwen4 with 1.2 GiB free, not with 0.9.
        with patch.object(resource_monitor, "sample", return_value=free(1.2)):
            self.assertTrue(api_runtime._chat_fits_beside(upscale, {}, pipeline))
        with patch.object(resource_monitor, "sample", return_value=free(0.9)):
            self.assertFalse(api_runtime._chat_fits_beside(upscale, {}, pipeline))
        # No chat model loaded: nothing to keep.
        self.assertFalse(api_runtime._chat_fits_beside(upscale, {}, SimpleNamespace(llm=None)))


if __name__ == "__main__":
    unittest.main()
