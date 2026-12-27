"""audio.cpp jobs that use a second installed model, and how it uses the processor:
a cloned voice kept from several takes, ACE Music's songs rendered by YuE2, voice
detectors by task and threads. Stand-in server and specs."""

import array
import base64
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.audiocpp import models, runtime, server
from ruinedfooocus.core import media_files
from ruinedfooocus.features.generation import audiocpp_pipeline
from tests.test_audiocpp_tasks import AUDIO, _spec, _wav


def _voice(*numbers):
    payload = base64.b64encode(array.array("f", numbers).tobytes()).decode()
    return {"artifacts": [{"kind": "speaker_embedding", "payload": payload}]}


def _codes():
    payload = base64.b64encode(b"[1, 2, 3]").decode()
    return {"artifacts": [{"id": "semantic.json", "kind": "semantic", "payload": payload}]}


SEED = {"name": "seed", "type": "int"}
STYLE = {"name": "style", "type": "string", "required": True}


class SecondModelTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        manager = SimpleNamespace(
            model_paths={
                "audio_cpp_path": str(self.root),
                "cache_path": str(self.root / "cache"),
                "temp_outputs_path": str(self.root / "outputs"),
            }
        )
        stop = {"name": "stop_after", "type": "enum", "values": ["abc", "semantic", "audio"]}
        self.specs = [
            _spec("cloner", "clone", [SEED]),
            _spec("wespeaker", "speaker"),
            _spec("ace_music", "music", [SEED, stop, {"name": "lyrics", "type": "string"}]),
            _spec(
                "yue2",
                "music",
                [
                    SEED,
                    STYLE,
                    {"name": "lyrics", "type": "string"},
                    {"name": "num_inference_steps", "type": "int", "default": 8, "min": 1},
                ],
            ),
        ]
        for item in (
            patch("ruinedfooocus.app.state.path_manager", manager, create=True),
            patch.object(runtime, "specs", side_effect=lambda: self.specs),
            patch.object(runtime, "status", return_value={"phase": "ready"}),
        ):
            item.start()
            self.addCleanup(item.stop)
        self.install("cloner", "wespeaker", "ace_music", "yue2")
        self.clip = self.root / "clip.wav"
        self.clip.write_bytes(_wav())

    def install(self, *families):
        for family in families:
            target = self.root / family / f"{family}.gguf"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"gguf")

    def option(self, model, name):
        found = models.model_settings(model)["options"]
        return next((option for option in found if option["name"] == name), None)

    def run_job(self, model, values, answers):
        """The job's requests as (model, request) and its events, with ``answers`` as
        the server's results in order."""
        sent, events, answers = [], [], iter(answers)

        def run_task(model_id, request, *_rest):
            request = json.loads(json.dumps(request))
            codes = (request.get("options") or {}).get("semantic_codes_file")
            if codes:
                request["codes"] = json.loads(Path(codes).read_text(encoding="utf-8"))
            sent.append((model_id, request))
            return next(answers)

        gen_data = {
            "task_id": 1,
            audiocpp_pipeline.MODEL_KEY: model,
            "prompt": "hello",
            "media_audio_path": str(self.clip),
            "seed": 7,
            "comfy_template_options": {"audiocpp": values},
        }
        worker = SimpleNamespace(add_result=lambda *args: events.append(args))
        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
            patch.object(server, "run_task", side_effect=run_task),
            patch.object(media_files, "audio_info", return_value={"duration": 0.5}),
        ):
            made = audiocpp_pipeline.pipeline().process(gen_data)
        texts = [event[2] for event in events if event[1] == "text"]
        return sent, texts, made

    def test_the_take_closest_to_the_voice_is_kept(self):
        takes = [{"audio": base64.b64encode(_wav(s)).decode()} for s in (0.3, 0.4, 0.5)]
        voices = [_voice(1, 0), _voice(0, 1), _voice(0.8, 0.6), _voice(0.6, 0.8)]
        sent, texts, made = self.run_job(
            "cloner_q8_0@clone", {models.KEEP_CLOSEST: "Best of 3"}, takes + voices
        )
        self.assertEqual([m for m, _ in sent[:3]], ["cloner_q8_0@clone"] * 3)
        self.assertEqual([r["seed"] for _, r in sent[:3]], [7, 8, 9])
        self.assertEqual([m for m, _ in sent[3:]], ["wespeaker_q8_0@speaker"] * 4)
        self.assertNotIn("options", sent[0][1])  # RF's own option stays with RF.
        self.assertEqual(made[0].path.read_bytes(), _wav(0.4))
        self.assertIn("Similarity to the voice: 80%", texts[-1])
        self.assertEqual(list((self.root / "cache" / "audio.cpp").glob("take-*")), [])

    def test_one_take_asks_no_encoder(self):
        sent, _, _ = self.run_job(
            "cloner_q8_0@clone", {models.KEEP_CLOSEST: "Off"}, [{"audio": AUDIO}]
        )
        self.assertEqual(len(sent), 1)

    def test_yue2_renders_the_song_ace_music_wrote(self):
        sent, _, made = self.run_job(
            "ace_music_q8_0@music",
            {models.RENDER_WITH: "yue2_q8_0", "lyrics": "[Verse]\nla"},
            [_codes(), {"audio": AUDIO}],
        )
        (_, composed), (renderer, song) = sent
        self.assertEqual(composed["options"], {"lyrics": "[Verse]\nla", "stop_after": "semantic"})
        self.assertEqual(renderer, "yue2_q8_0@music")
        self.assertEqual(song["codes"], [1, 2, 3])
        self.assertNotIn("text", song)
        self.assertEqual(song["options"]["num_inference_steps"], 32)
        self.assertEqual(
            (song["options"]["lyrics"], song["options"]["style"]), ("[Verse]\nla", "hello")
        )
        self.assertEqual(song["seed"], 7)
        self.assertEqual(len(made), 1)
        self.assertFalse((self.root / "outputs").exists())  # The codes were only a step.

    def test_ace_music_can_return_the_score_alone(self):
        _, texts, made = self.run_job(
            "ace_music_q8_0@music", {"stop_after": "semantic"}, [_codes()]
        )
        self.assertEqual(made, [])
        self.assertIn("Saved ", texts[-1])
        self.assertEqual(len(list((self.root / "outputs").rglob("*.json"))), 1)

    def test_the_options_show_only_with_the_second_model(self):
        self.assertIsNotNone(self.option("cloner_q8_0@clone", models.KEEP_CLOSEST))
        choices = self.option("ace_music_q8_0@music", models.RENDER_WITH)["choices"]
        self.assertEqual(choices, [models.NO_MODEL, "yue2_q8_0"])
        for family in ("wespeaker", "yue2"):
            (self.root / family / f"{family}.gguf").unlink()
        self.assertIsNone(self.option("cloner_q8_0@clone", models.KEEP_CLOSEST))
        self.assertIsNone(self.option("ace_music_q8_0@music", models.RENDER_WITH))

    def test_any_installed_voice_detector_helps_a_transcriber(self):
        asr = _spec("listener", "asr")
        asr["options"]["session"] = [{"name": "vad_model_path", "type": "string"}]
        self.specs = [asr, _spec("firered_vad", "vad"), _spec("gigaam_vad", "vad")]
        self.assertEqual(models.vad_session(asr), {})
        self.install("gigaam_vad")
        self.assertIn("gigaam_vad", models.vad_session(asr)["vad_model_path"])
        self.install("firered_vad")
        self.assertIn("firered_vad", models.vad_session(asr)["vad_model_path"])


class ProcessorTests(unittest.TestCase):
    def test_a_thread_per_core_on_the_processor(self):
        with patch("psutil.cpu_count", return_value=6):
            self.assertEqual(server._config(1, [], "cpu")["threads"], 6)
            self.assertNotIn("threads", server._config(1, [], "vulkan"))


if __name__ == "__main__":
    unittest.main()
