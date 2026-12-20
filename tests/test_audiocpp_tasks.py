"""One representative run per audio.cpp task through the real pipeline, with a
stand-in server: the request each task sends (route, text, source, options) and the
result it returns (audio, text with timings, video). Stand-in specs, no weights."""

import base64
import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.audiocpp import models, runtime, server
from ruinedfooocus.core import media_files
from ruinedfooocus.features.generation import audiocpp_pipeline

HF = {"download": {"kind": "huggingface_snapshot", "repo": "audio-cpp/audio.cpp-gguf"}}


def _wav(seconds=0.5, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x00\x00" * int(seconds * rate))
    return buffer.getvalue()


def _spec(family, task, request=()):
    return {
        "family": family,
        "tasks": [task],
        "options": {"request": list(request)},
        "package_defaults": HF,
        "packages": [
            {
                "id": f"{family}_q8_0",
                "format": "gguf",
                "target_directory": family,
                "files": [f"{family}/{family}.gguf"],
                "strip_prefix": family,
            }
        ],
    }


AUDIO = base64.b64encode(_wav()).decode()
SEGMENTS = {
    "sample_rate": 16000,
    "segments": [{"start_sample": 0, "end_sample": 8000, "text": "hello"}],
}
# (task, spec request options, values sent, server result, what the job returns)
CASES = {
    "sfx": (
        [{"name": "duration_sec", "type": "float", "min": 0}],
        {"duration_sec": 2.0},
        {"audio": AUDIO},
        "audio",
    ),
    "s2s": ([{"name": "strength", "type": "float"}], {"strength": 0.5}, {"audio": AUDIO}, "audio"),
    "align": (
        [{"name": "language", "type": "string"}],
        {"language": "en"},
        {"text": "hello", "words": [{"start_sample": 0, "end_sample": 8000, "text": "hello"}]},
        "text",
    ),
    "vad": (
        [{"name": "threshold", "type": "float", "min": 0, "max": 1}],
        {"threshold": 0},
        SEGMENTS,
        "text",
    ),
    "classify": (
        [{"name": "top_k", "type": "int", "min": 1}],
        {"top_k": 3},
        {"text": "speech: 0.98", "labels": [{"label": "speech", "score": 0.98}]},
        "text",
    ),
    "wake_word": (
        [{"name": "keyword", "type": "string"}],
        {"keyword": "hey rf"},
        {"text": "detected", "detections": [{"start_sample": 1600, "score": 0.9}]},
        "text",
    ),
    "turn": (
        [{"name": "smart_turn", "type": "bool"}],
        {"smart_turn": False},
        {"text": "end of turn", "probability": 0.8},
        "text",
    ),
}


class AudioCppTaskTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        manager = SimpleNamespace(
            model_paths={
                "audio_cpp_path": str(self.root),
                "cache_path": str(self.root / "cache"),
                "temp_outputs_path": str(self.root / "outputs"),
            }
        )
        specs = [_spec(f"fam_{task}", task, request) for task, (request, *_rest) in CASES.items()]
        # A talking-portrait family: declared as "sfx", run as a talking video.
        specs.append(
            _spec(
                "ditto",
                "sfx",
                [
                    {
                        "name": "reference_image_file",
                        "type": "string",
                        "description": "Source portrait image; provide this or reference_video_file.",
                    },
                    {
                        "name": "reference_video_file",
                        "type": "string",
                        "description": "Source portrait video; provide this or reference_image_file.",
                    },
                ],
            )
        )
        for item in (
            patch("ruinedfooocus.app.state.path_manager", manager, create=True),
            patch.object(runtime, "specs", return_value=specs),
            patch.object(runtime, "status", return_value={"phase": "ready"}),
        ):
            item.start()
            self.addCleanup(item.stop)
        # The Qwen3 forced aligner's spec: languages listed, no language option.
        aligner = _spec("aligner", "align", [{"name": "clamp_timestamps_to_audio", "type": "bool"}])
        aligner["languages"] = ["zh", "en", "ja"]
        specs.append(aligner)
        for task in [*CASES, "ditto", "aligner"]:
            folder = task if task in ("ditto", "aligner") else f"fam_{task}"
            target = self.root / folder / f"{folder}.gguf"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"gguf")
        self.source = self.root / "clip.wav"
        self.source.write_bytes(_wav())

    def run_task(self, task):
        _request, values, result, output = CASES[task]
        sent, events = [], []
        worker = SimpleNamespace(add_result=lambda *args: events.append(args))
        model = f"fam_{task}_q8_0@{task}"
        gen_data = {
            "task_id": 1,
            audiocpp_pipeline.MODEL_KEY: model,
            "prompt": "hello" if task in ("sfx", "align") else "",
            "media_audio_path": str(self.source),
            "seed": 3,
            "comfy_template_options": {"audiocpp": values},
        }
        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
            patch.object(
                server, "run_task", side_effect=lambda m, r, *_: sent.append((m, r)) or result
            ),
            patch.object(server, "speech", side_effect=AssertionError("not a speech task")),
            patch.object(media_files, "audio_info", return_value={"duration": 0.5}),
        ):
            produced = audiocpp_pipeline.pipeline().process(gen_data)
        return sent, events, produced, output

    def test_each_task_sends_its_request_and_returns_its_kind(self):
        for task in CASES:
            with self.subTest(task=task):
                sent, events, produced, output = self.run_task(task)
                self.assertEqual(len(sent), 1)
                model, request = sent[0]
                self.assertEqual(model, f"fam_{task}_q8_0@{task}")
                if task == "align":
                    # An aligner's language goes with the transcript, as the request's
                    # own field (MMS reads it from there only).
                    self.assertEqual(request["language"], "en")
                    self.assertNotIn("options", request)
                else:
                    self.assertEqual(request["options"], CASES[task][1])  # zero and false kept
                # None of these specs declares a seed; servers refuse one they don't.
                self.assertNotIn("seed", request)
                if task == "sfx":
                    self.assertEqual(request["text"], "hello")
                    self.assertNotIn("audio", request)  # made from the prompt
                else:
                    self.assertTrue(request["audio"].endswith(".wav"))
                if task == "align":
                    self.assertEqual(request["text"], "hello")  # the transcript to align
                texts = [event[2] for event in events if event[1] == "text"]
                if output == "text":
                    self.assertEqual(produced, [])
                    self.assertTrue(texts and texts[-1])
                else:
                    self.assertEqual([item.kind for item in produced], ["audio"])
                    self.assertTrue(produced[0].path.is_file())

    def test_talking_video_sends_the_portrait_and_returns_an_mp4(self):
        import numpy as np

        portrait = self.root / "face.png"
        portrait.write_bytes(b"png")
        frames = np.zeros((5, 16, 16, 3), dtype=np.uint8)
        result = {
            "artifacts": [
                {
                    "id": "ditto_video_rgb24",
                    "kind": "custom",
                    "payload": base64.b64encode(frames.tobytes()).decode(),
                    "meta": {
                        "format": "rgb24",
                        "width": "16",
                        "height": "16",
                        "frames": "5",
                        "fps": "25",
                    },
                }
            ]
        }
        sent = []
        worker = SimpleNamespace(add_result=lambda *args: None)
        gen_data = {
            "task_id": 1,
            audiocpp_pipeline.MODEL_KEY: "ditto_q8_0@talking",
            "prompt": "",
            "media_audio_path": str(self.source),
            "comfy_template_options": {"audiocpp": {"reference_image_file": str(portrait)}},
        }
        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
            patch.object(
                server, "run_task", side_effect=lambda m, r, *_: sent.append((m, r)) or result
            ),
        ):
            produced = audiocpp_pipeline.pipeline().process(gen_data)
        model, request = sent[0]
        self.assertEqual(model, "ditto_q8_0@talking")
        self.assertEqual(request["options"], {"reference_image_file": str(portrait)})
        self.assertTrue(request["audio"].endswith(".wav"))  # the driving speech
        self.assertEqual([item.kind for item in produced], ["video"])
        self.assertEqual(produced[0].path.suffix, ".mp4")
        self.assertEqual(produced[0].info["frames"], 5)

    def test_alignment_sends_the_language_as_the_request_field(self):
        settings = models.model_settings("aligner_q8_0@align")
        language = next(o for o in settings["options"] if o["name"] == "language")
        self.assertEqual((language["kind"], language["choices"]), ("COMBO", ["zh", "en", "ja"]))
        self.assertTrue(language["required"])
        self.assertEqual(
            models.validate("aligner_q8_0@align", {}), ["'language' is required for this model."]
        )
        sent = []
        worker = SimpleNamespace(add_result=lambda *args: None)
        gen_data = {
            "task_id": 1,
            audiocpp_pipeline.MODEL_KEY: "aligner_q8_0@align",
            "prompt": "This voice was cloned.",
            "media_audio_path": str(self.source),
            "comfy_template_options": {
                "audiocpp": {"language": "en", "clamp_timestamps_to_audio": True}
            },
        }
        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
            patch.object(
                server, "run_task", side_effect=lambda m, r, *_: sent.append(r) or {"text": "ok"}
            ),
        ):
            audiocpp_pipeline.pipeline().process(gen_data)
        request = sent[0]
        self.assertEqual(request["language"], "en")
        self.assertEqual(request["text"], "This voice was cloned.")
        self.assertEqual(request["options"], {"clamp_timestamps_to_audio": True})

    def test_seeds_stay_in_audio_cpps_range(self):
        for seed in (-1, 5, 2**31, 2**63 - 1):
            value = audiocpp_pipeline._seed({"seed": seed})
            self.assertTrue(0 <= value < 2**31, seed)
        self.assertEqual(audiocpp_pipeline._seed({"seed": 5}), 5)

    def test_structured_results_read_as_text(self):
        scores = {
            "schema": "ced.classification.v1",
            "data": {
                "scores": [{"label": "Music", "score": 0.1}, {"label": "Speech", "score": 0.87}]
            },
        }
        self.assertEqual(server._structured(json.dumps(scores)), "Speech — 87.0%\nMusic — 10.0%")
        turn = {"schema": "smart_turn.v1", "data": {"complete": True, "probability": 0.9894}}
        self.assertEqual(server._structured(json.dumps(turn)), "End of turn: yes (98.9%)")
        self.assertEqual(server._structured("plain words"), "plain words")

    def test_tasks_route_to_audiocpp_codes(self):
        routes = {
            task: models.TASKS[models.rf_task({"family": "x"}, task)]["route"] for task in CASES
        }
        self.assertEqual(
            routes,
            {
                "sfx": "gen",
                "s2s": "s2s",
                "align": "align",
                "vad": "vad",
                "classify": "cls",
                "wake_word": "wake",
                "turn": "turn",
            },
        )

    def test_alignment_needs_its_transcript(self):
        _request, _values, _result, _output = CASES["align"]
        worker = SimpleNamespace(add_result=lambda *args: None)
        gen_data = {
            "task_id": 1,
            audiocpp_pipeline.MODEL_KEY: "fam_align_q8_0@align",
            "prompt": "",
            "media_audio_path": str(self.source),
            "comfy_template_options": {},
        }
        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
            patch.object(server, "run_task", side_effect=AssertionError("must not run")),
        ):
            with self.assertRaises(ValueError):
                audiocpp_pipeline.pipeline().process(gen_data)


if __name__ == "__main__":
    unittest.main()


class RequiredRateTest(unittest.TestCase):
    def test_reads_the_rate_a_model_asked_for(self):
        from ruinedfooocus.features.generation import audiocpp_pipeline as pipeline

        error = RuntimeError(
            "audio.cpp: RoFormer prepare() sample rate mismatch: expected 44100, got 48000"
        )
        self.assertEqual(pipeline._required_rate(error), 44100)
        self.assertIsNone(pipeline._required_rate(RuntimeError("audio.cpp: out of memory")))
