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

    def test_a_slightly_wrong_model_name_still_means_the_model(self):
        models = {
            "hunyuan3d-dit-v2_fp16.safetensors": "one",
            "hunyuan3d-dit-v2-mv_fp16.safetensors": "views",
            "pixal3d_multiview_int8_convrot.safetensors": "pixal",
        }
        self.assertEqual(media_tools._closest("hunyuan3d-dit-v2-fp16.safetensors", models), "one")
        self.assertEqual(media_tools._closest("Pixal3D multiview int8 convrot", models), "pixal")
        for other in ("trellis2.safetensors", "", None):
            self.assertIsNone(media_tools._closest(other, models))

    def test_asking_for_sound_counts_as_asking_for_media(self):
        from ruinedfooocus.features.chat.image_tool_requests import asks_for_media

        for text in ("Say this as an audio file: Ready.", "Озвучь этот текст", "Read this aloud"):
            self.assertTrue(asks_for_media(text), text)
        for text in ("Hi.", "Say hi to me.", "What is the capital of Norway?"):
            self.assertFalse(asks_for_media(text), text)

    def test_chat_offers_only_the_media_switched_on(self):
        names = [tool["function"]["name"] for tool in media_tools.schemas(["3d"])]
        self.assertEqual(names, ["generate_3d"])
        self.assertEqual(media_tools.schemas([]), [])

    def test_tools_only_for_media_with_a_model(self):
        names = [tool["function"]["name"] for tool in media_tools.schemas()]
        self.assertEqual(names, ["generate_video", "generate_3d"])
        three_d = media_tools.schemas()[1]["function"]["parameters"]
        self.assertEqual(three_d["properties"]["model"]["enum"], ["pixal3d.safetensors"])
        self.assertIn("needs a picture", three_d["properties"]["model"]["description"])
        self.assertIn("picture", three_d["required"])

    def test_a_missing_model_says_what_to_do(self):
        with self.assertRaisesRegex(media_tools.MediaToolError, "Name the 3d model.*pixal3d"):
            media_tools.start("generate_3d", {"prompt": "a chair"})
        MODELS["audio"] = []
        with self.assertRaisesRegex(
            media_tools.MediaToolError, "No audio model is installed.*Models → Audio"
        ):
            media_tools.start("generate_audio", {"prompt": "hello"})

    def test_unknown_model_and_missing_picture_are_refused(self):
        with self.assertRaisesRegex(media_tools.MediaToolError, "not an installed"):
            media_tools.start("generate_3d", {"model": "nope", "prompt": "", "picture": None})
        with mock.patch.object(media_tools, "latest_image", return_value=None):
            with self.assertRaisesRegex(media_tools.MediaToolError, "needs a picture"):
                media_tools.start(
                    "generate_3d",
                    {"model": "pixal3d.safetensors", "prompt": "", "picture": "attached"},
                )

    def test_a_3d_request_without_a_picture_carries_a_prompt_to_draw_one(self):
        # latest=False: never the newest picture from elsewhere (a chair for a dragon).
        with mock.patch.object(media_tools, "latest_image", return_value="chair.png"):
            with self.assertRaises(media_tools.NeedsPicture) as caught:
                media_tools.start(
                    "generate_3d",
                    {"model": "pixal3d.safetensors", "prompt": "a dragon", "picture": "latest"},
                    latest=False,
                )
        self.assertIn("a dragon, the whole subject", caught.exception.prompt)

    def test_seconds_become_frames_the_model_accepts(self):
        clip = media_tools._clip_length(
            {
                "length": {"default": 121, "min": 1, "max": 4096, "step": 4},
                "frame_rate": {"default": 24},
            }
        )
        self.assertEqual(clip["seconds"], 5.0)
        self.assertEqual([media_tools._frames(clip, s) for s in (2, 5, 60)], [49, 121, 121])
        self.assertIsNone(media_tools._clip_length({"length": None, "frame_rate": None}))

    def test_an_installed_few_step_lora_makes_videos_fast(self):
        import ruinedfooocus.app.state as shared

        lora = "Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors"
        models = mock.Mock(get_names=mock.Mock(return_value=["style.safetensors", lora]))
        with mock.patch.object(shared, "models", models, create=True):
            fast = media_tools._speed("wan2.2_ti2v_5B_fp16.safetensors")
            self.assertEqual((fast["loras"][0]["name"], fast["steps"], fast["cfg"]), (lora, 4, 1.0))
            self.assertEqual(media_tools._speed("ltx-2.5.safetensors"), {})

    def test_a_missing_speed_lora_is_offered_as_a_download(self):
        from ruinedfooocus.features.generation import speed_loras

        speed = speed_loras.for_model("video/wan2.2_ti2v_5B_fp16.safetensors", [])
        self.assertIsNone(speed["lora"])
        self.assertRegex(speed["download"]["filename"], "(?i)turbo")
        self.assertIsNone(speed_loras.for_model("Wan2.2-TI2V-5B-Turbo.safetensors", []))

    def test_media_without_a_model_are_named(self):
        self.assertEqual(media_tools.missing(["video", "3d"]), "")
        self.assertIn("audio", media_tools.missing(["3d", "audio"]))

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

    def test_a_song_gets_its_words_and_speech_does_not(self):
        base = {"needs": [], "accepts": [], "from_prompt": True}
        singer = {**base, "value": "yue2.safetensors", "label": "YuE2", "lyrics": ("song", "w")}
        speaker = {**base, "value": "audiocpp:kokoro", "label": "Kokoro", "lyrics": None}
        submit = "ruinedfooocus.server.routes.generation.submit_job"
        with (
            mock.patch.object(media_tools, "installed", return_value=[singer, speaker]),
            mock.patch(submit, return_value={"job_id": 4}) as job,
        ):
            [tool] = media_tools.schemas(["audio"])
            self.assertIn("lyrics", tool["function"]["parameters"]["properties"])
            call = {
                "model": "yue2.safetensors",
                "prompt": "folk",
                "lyrics": "[Verse] Hey (hey) [Chorus] Ho",
            }
            media_tools.start("generate_audio", call)
            request = job.call_args.args[0]
            self.assertEqual(request.prompt, "folk")
            self.assertEqual(
                request.comfy_template_options, {"song": {"w": "[Verse]\nHey (hey)\n[Chorus]\nHo"}}
            )
            media_tools.start("generate_audio", {**call, "lyrics": None})
            self.assertEqual(job.call_args.args[0].comfy_template_options, {})
            with self.assertRaisesRegex(media_tools.MediaToolError, "does not sing.*YuE2"):
                media_tools.start("generate_audio", {**call, "model": "audiocpp:kokoro"})
        with mock.patch.object(media_tools, "installed", return_value=[speaker]):
            [tool] = media_tools.schemas(["audio"])
            self.assertNotIn("lyrics", tool["function"]["parameters"]["properties"])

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

    def test_dialogue_models_take_one_preset_voice_per_speaker(self):
        vibe = {
            "value": "audiocpp:vibevoice",
            "label": "VibeVoice",
            "needs": [],
            "accepts": [],
            "from_prompt": True,
            "speakers": {
                "option": "voice_samples",
                "kind": "SPEAKERS",
                "max": 4,
                "example": "Speaker 1: Hi\nSpeaker 2: Hello",
                "presets": ["preset:af_heart", "preset:am_michael"],
            },
        }
        fish = dict(
            vibe,
            value="audiocpp:fish",
            label="Fish",
            speakers=dict(vibe["speakers"], option="multi_reference_cond", kind="VOICE_PAIRS"),
        )
        MODELS["audio"] = [vibe, fish]
        self.addCleanup(MODELS.__setitem__, "audio", [])
        tool = next(t for t in media_tools.schemas() if t["function"]["name"] == "generate_audio")
        speakers = tool["function"]["parameters"]["properties"]["speakers"]
        self.assertEqual(speakers["items"]["enum"], ["preset:af_heart", "preset:am_michael"])
        with mock.patch(
            "ruinedfooocus.server.routes.generation.submit_job", return_value={"job_id": 1}
        ) as submit:
            media_tools.start(
                "generate_audio",
                {
                    "model": "audiocpp:vibevoice",
                    "prompt": "Speaker 1: Hi",
                    "speakers": ["preset:af_heart", "preset:am_michael"],
                },
            )
            media_tools.start(
                "generate_audio",
                {
                    "model": "audiocpp:fish",
                    "prompt": "<|speaker:0|>Hi",
                    "speakers": ["preset:am_michael"],
                },
            )
        first, second = (
            call.args[0].comfy_template_options["audiocpp"] for call in submit.call_args_list
        )
        self.assertEqual(first, {"voice_samples": "preset:af_heart,preset:am_michael"})
        self.assertEqual(
            second, {"multi_reference_cond": '[{"audio": "preset:am_michael", "text": ""}]'}
        )
        with self.assertRaisesRegex(media_tools.MediaToolError, "at most 4"):
            media_tools.start(
                "generate_audio",
                {"model": "audiocpp:vibevoice", "prompt": "x", "speakers": ["preset:af_heart"] * 5},
            )
        with self.assertRaisesRegex(media_tools.MediaToolError, "Unknown preset"):
            media_tools.start(
                "generate_audio",
                {"model": "audiocpp:vibevoice", "prompt": "x", "speakers": ["preset:zz"]},
            )

    def test_mcp_offers_chats_media_tools_with_a_picture_as_base64(self):
        from ruinedfooocus.server.access import mcp_tools

        tools = {tool["name"]: tool for tool in mcp_tools()}
        self.assertTrue(
            {"list_models", "generate_image", "upscale_image", "review_image"} <= set(tools)
        )
        # Chat's tools for each medium with a model: video and 3D, no audio here.
        self.assertIn("generate_video", tools)
        self.assertIn("generate_3d", tools)
        self.assertNotIn("generate_audio", tools)
        # The same inputs as Chat's, but a picture is sent, not picked from Chat.
        properties = tools["generate_3d"]["inputSchema"]["properties"]
        self.assertIn("image_base64", properties)
        self.assertNotIn("picture", properties)
        self.assertEqual(properties["model"]["enum"], ["pixal3d.safetensors"])

    def test_optional_stream_placeholders_do_not_break_a_tool_call(self):
        from ruinedfooocus.features.chat.image_tool_requests import ImageToolCallBuffer

        buffer = ImageToolCallBuffer()
        buffer.add([])
        self.assertFalse(buffer.seen)
        buffer.add([{"id": "call-1", "function": {"name": "process_image", "arguments": None}}])
        buffer.add([{"id": None, "function": {"name": None, "arguments": '{"prompt":"sharp"}'}}])
        self.assertIsNone(buffer.error)
        self.assertEqual(buffer.call["id"], "call-1")
        self.assertEqual(buffer.call["function"]["name"], "process_image")
        self.assertEqual(buffer.call["function"]["arguments"], '{"prompt":"sharp"}')


class ReplayTests(unittest.TestCase):
    def test_an_earlier_job_is_replayed_as_its_tool_call(self):
        with mock.patch.dict(media_tools._started, {7: ("generate_video", '{"prompt": "a"}')}):
            call, result, said = media_tools.replay("Sure.\n\n[[rf-job:7]]", "c1")
        self.assertEqual(call["tool_calls"][0]["function"]["name"], "generate_video")
        self.assertEqual(result["tool_call_id"], call["tool_calls"][0]["id"])
        self.assertEqual(said["content"], "Sure.")

    def test_a_job_of_an_earlier_run_leaves_only_the_words(self):
        self.assertEqual(
            media_tools.replay("Done.\n\n[[rf-job:-1]]", "c1"),
            [{"role": "assistant", "content": "Done."}],
        )
        self.assertEqual(media_tools.replay("No job here.", "c1"), [])

    def test_a_marker_the_model_typed_shows_no_other_job(self):
        text = media_tools.answered("Making it again:\n\n[[rf-job:16]]")
        self.assertNotIn("rf-job", text)
        self.assertIn("No new job was started", text)
        self.assertEqual(media_tools.answered("Hello."), "Hello.")


if __name__ == "__main__":
    unittest.main()


class Hunyuan3DBindingTests(unittest.TestCase):
    def test_image_only_checkpoint_loader_takes_the_chosen_model(self):
        from ruinedfooocus.backends.comfy import template_classes
        from ruinedfooocus.features.generation import comfy_templates

        self.assertEqual(comfy_templates.MODEL_LOADERS["ImageOnlyCheckpointLoader"], "checkpoints")
        self.assertIn("ImageOnlyCheckpointLoader", template_classes.MODEL_LOADERS)


class MediaToolSizeTests(unittest.TestCase):
    def test_many_models_stay_within_the_description_budget(self):
        models = [
            {
                "value": f"audiocpp:model_{kind}_{n}",
                "label": f"Model {n} ({kind}, audio.cpp)",
                "needs": [],
                "accepts": [],
                "from_prompt": True,
                "about": "A long description of what this model does. " * 10,
                "kind": kind,
            }
            for kind in ("tts", "design", "music", "sfx")
            for n in range(20)
        ]
        described = media_tools._described(models)
        self.assertLessEqual(
            sum(len(media_tools._describe(m)) for m in described), media_tools.DESCRIBE_BUDGET
        )
        # Every kind is described before any kind gets a second model.
        self.assertEqual({m["kind"] for m in described[:4]}, {"tts", "design", "music", "sfx"})
        self.assertIn("more are installed", media_tools._models_description(models))


class LanguageMatchTests(unittest.TestCase):
    def test_names_and_codes_find_each_other(self):
        self.assertEqual(media_tools._match_language("English", ["auto", "en", "ja"]), "en")
        self.assertEqual(media_tools._match_language("en-US", ["en", "ja"]), "en")
        self.assertEqual(media_tools._match_language("en", ["English", "Japanese"]), "English")
        self.assertEqual(media_tools._match_language("japanese", ["en-us", "ja"]), "ja")
        self.assertIsNone(media_tools._match_language("Klingon", ["en", "ja"]))


class SpeechLanguageTests(unittest.TestCase):
    def test_a_voice_that_speaks_the_language_replaces_one_that_does_not(self):
        kokoro = {"value": "k", "kind": "tts", "language": {"choices": ["en", "ja"]}}
        supertonic = {"value": "s", "kind": "tts", "language": {"choices": ["en", "uk"]}}
        models = [kokoro, supertonic]
        self.assertIs(media_tools._speaks(kokoro, models, {"language": "uk"}), supertonic)
        self.assertIs(media_tools._speaks(kokoro, models, {"language": "en"}), kokoro)
        # Chosen voices belong to the model picked.
        self.assertIs(
            media_tools._speaks(kokoro, models, {"language": "uk", "speakers": ["af"]}), kokoro
        )
