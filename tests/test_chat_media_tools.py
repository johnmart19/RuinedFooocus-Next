"""Chat's media tools: offered per installed medium; each call queues one job."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ruinedfooocus.features.chat import media_tools

MODELS = {
    "video": [
        {
            "value": "wan.safetensors",
            "label": "wan",
            "needs": [],
            "accepts": ["image"],
            "from_prompt": True,
        }
    ],
    "3d": [
        {
            "value": "pixal3d.safetensors",
            "label": "pixal3d",
            "needs": ["image"],
            "accepts": ["image"],
            "from_prompt": False,
        }
    ],
    "audio": [],
}


def _installed(media):
    return MODELS[media]


class MediaToolTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(media_tools, "installed", side_effect=_installed)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_tools_only_for_media_with_a_model(self):
        names = [tool["function"]["name"] for tool in media_tools.schemas()]
        self.assertEqual(names, ["generate_video", "generate_3d"])
        three_d = media_tools.schemas()[1]["function"]["parameters"]
        self.assertEqual(three_d["properties"]["model"]["enum"], ["pixal3d.safetensors"])
        self.assertIn("needs a picture", three_d["properties"]["model"]["description"])
        self.assertIn("picture", three_d["required"])

    def test_unknown_model_and_missing_picture_are_refused(self):
        with self.assertRaisesRegex(media_tools.MediaToolError, "not an installed"):
            media_tools.start("generate_3d", {"model": "nope", "prompt": "", "picture": None})
        with mock.patch.object(media_tools, "latest_image", return_value=None):
            with self.assertRaisesRegex(media_tools.MediaToolError, "needs a picture"):
                media_tools.start(
                    "generate_3d",
                    {"model": "pixal3d.safetensors", "prompt": "", "picture": "attached"},
                )

    def test_call_queues_a_chat_job_with_the_attached_picture(self):
        picture = Path(tempfile.mkdtemp()) / "girl.png"
        picture.write_bytes(b"png")
        with mock.patch(
            "ruinedfooocus.server.routes.generation.submit_job", return_value={"job_id": 7}
        ) as submit:
            job = media_tools.start(
                "generate_3d",
                '{"model": "pixal3d.safetensors", "prompt": "", "picture": "attached"}',
                attached=[str(picture)],
                owner=("ui", "local"),
            )
        self.assertEqual(job, 7)
        request, owner = submit.call_args.args
        self.assertEqual(request.checkpoint, "pixal3d.safetensors")
        self.assertEqual(request.media_image, str(picture))
        self.assertEqual(request.origin, "chat")
        self.assertEqual(owner, ("ui", "local"))
        self.assertEqual(media_tools.marker(7), "[[rf-job:7]]")

    def test_prompt_only_video_needs_no_picture(self):
        with mock.patch(
            "ruinedfooocus.server.routes.generation.submit_job", return_value={"job_id": 3}
        ) as submit:
            media_tools.start(
                "generate_video", {"model": "wan.safetensors", "prompt": "waves", "picture": None}
            )
        self.assertIsNone(submit.call_args.args[0].media_image)

    def test_each_model_says_what_it_is_for(self):
        model = {
            "value": "audiocpp:irodori",
            "label": "Irodori",
            "needs": [],
            "accepts": [],
            "from_prompt": True,
            "about": "Japanese TTS with voice cloning",
        }
        self.assertIn("Japanese TTS", media_tools._describe(model))
        self.assertIn("language matches the text", media_tools.GUIDANCE)

    def test_mcp_lists_the_media_tools(self):
        from ruinedfooocus.server.access import MCP_TOOLS

        names = {tool["name"] for tool in MCP_TOOLS}
        self.assertTrue({"list_media_models", "generate_media"} <= names)


if __name__ == "__main__":
    unittest.main()


class Hunyuan3DBindingTests(unittest.TestCase):
    def test_image_only_checkpoint_loader_takes_the_chosen_model(self):
        from ruinedfooocus.backends.comfy import template_classes
        from ruinedfooocus.features.generation import comfy_templates

        self.assertEqual(comfy_templates.MODEL_LOADERS["ImageOnlyCheckpointLoader"], "checkpoints")
        self.assertIn("ImageOnlyCheckpointLoader", template_classes.MODEL_LOADERS)
