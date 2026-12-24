"""What a workflow job asks for and gets: sampling per picture, Turbo however it is set,
missing files, staged inputs, LoRAs beside the refiner, and answers kept between starts."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from ruinedfooocus.backends.comfy import openvino_image, workflow_templates as wt
from ruinedfooocus.features.generation import comfy_templates as ct


def sampler(**values):
    return {"class_type": "KSampler", "inputs": values}


class BatchSamplingTests(unittest.TestCase):
    ASKED = {"steps": 40, "cfg": 7.5, "sampler_name": "dpmpp_2m", "scheduler": "karras"}

    def pictures(self, data, graph):
        seen = []

        def build(_template, _path, request, *_rest):
            seen.append({key: request.get(key) for key in self.ASKED})
            return graph(request), ["9"]

        pipe = ct.pipeline("t")
        with (
            patch.object(ct, "template_kind", return_value="image"),
            patch.object(ct, "build", side_effect=build),
            patch.object(ct.pipeline, "_run", return_value=[]),
        ):
            pipe.process(data)
            saved = {key: data[key] for key in self.ASKED}
            pipe.process(data)
        return seen, saved

    def test_every_picture_of_a_hires_batch_gets_the_requests_sampling(self):
        def graph(request):
            values = {key: request[key] for key in self.ASKED}
            return {"3": sampler(**values), "rf:hires-sample": sampler(**{**values, "steps": 10})}

        seen, saved = self.pictures(dict(self.ASKED), graph)
        self.assertEqual(seen, [self.ASKED, self.ASKED])
        self.assertEqual(saved, self.ASKED)  # What the picture's settings name.

    def test_a_workflow_without_cfg_does_not_take_it_from_the_next_picture(self):
        seen, saved = self.pictures(dict(self.ASKED), lambda _r: {"3": sampler(steps=8)})
        self.assertEqual((saved["steps"], saved["cfg"]), (8, None))
        self.assertEqual(seen[1], self.ASKED)

    def test_a_value_changed_between_two_runs_is_kept(self):
        data = dict(self.ASKED)
        data[ct.ASKED_KEY] = {"steps": (40, 8), "cfg": (7.5, None)}
        data.update(steps=12, cfg=None)
        ct._ask_again(data)
        self.assertEqual((data["steps"], data["cfg"]), (12, 7.5))


class RestartTests(unittest.TestCase):
    def test_a_restart_for_memory_does_not_use_up_the_last_try(self):
        paces, answers = [], []
        failed = ct.workflow_runner.WorkflowError

        class Pace(ct.StepPace):
            def __init__(self, *args):
                super().__init__(*args)
                paces.append(self)

        def run(*_args, **_options):
            answers.append(1)
            if len(answers) < 3:
                raise failed(f"The {ct.MAGIC_PROMPT_FAILED}")
            if len(answers) == 3:
                paces[0].slipped = True
                raise failed("execution_interrupted")
            return []

        prompt = {"1": {"class_type": "Ideogram46MagicPrompt", "inputs": {"seed": 1}}}
        with (
            patch.object(ct, "StepPace", Pace),
            patch.object(ct.workflow_runner, "run", run),
            patch.object(ct.workflow_runner, "release"),
            patch.object(ct, "safe_template_kind", return_value="image"),
        ):
            self.assertEqual(ct.pipeline("t")._run({}, None, prompt, []), [])
        self.assertEqual(len(answers), 4)


class MissingFileTests(unittest.TestCase):
    def missing(self, data, compose, specs):
        from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

        files = [{"name": "model.safetensors"}, {"name": "unused.safetensors"}]
        with (
            patch.object(ct, "_candidate", return_value=("t", "m", {})),
            patch.object(ct, "media_loader_specs", return_value=specs),
            patch.object(ct, "compose", side_effect=compose),
            patch.object(catalogue, "required_files", return_value=files),
            patch.object(catalogue, "installed_file", return_value=None),
        ):
            return [item["name"] for item in ct.missing_downloads(data, {}, object())]

    def test_a_workflow_that_starts_from_media_names_its_missing_files(self):
        needed = [ct.MEDIA_IMAGE_KEY, ct.MEDIA_END_IMAGE_KEY, ct.MEDIA_VIDEO_KEY]

        def compose(_template, _path, data, **_options):
            if not all(data.get(key) for key in needed) or data.get(ct.MEDIA_AUDIO_KEY):
                raise ValueError("this workflow starts from an image: add one")
            return {"1": {"class_type": "L", "inputs": {"unet_name": "model.safetensors"}}}, []

        specs = {"images": 1, "end_image": True, "videos": 1, "audios": 0}
        self.assertEqual(self.missing({}, compose, specs), ["model.safetensors"])

    def test_an_unreadable_graph_is_logged(self):
        def compose(*_args, **_options):
            raise ValueError("no such input")

        with self.assertLogs(level="INFO") as log:
            self.assertEqual(self.missing({}, compose, None), [])
        self.assertIn("no such input", log.output[0])


class TurboTests(unittest.TestCase):
    OPTIONS = (
        {"name": "value", "label": "Turbo mode", "kind": "BOOLEAN", "default": False},
        {"name": "9.on", "label": "Lightning", "kind": "BOOLEAN", "default": False,
         "node_input": True},
        {"name": "x", "label": "Shift", "kind": "FLOAT", "default": 3.0},
    )  # fmt: skip

    def test_turbo_is_known_by_name_label_and_word(self):
        with patch.object(ct, "options", return_value=list(self.OPTIONS)):
            for chosen, on in (
                ({}, False),
                ({"value": True}, True),
                ({"Turbo mode": True}, True),
                ({"turbo mode": "true"}, True),
                ({"Turbo mode": "false"}, False),
                ({"9.on": True}, True),
                ({"Shift": 5}, False),
            ):
                self.assertEqual(ct.few_step_mode("t", chosen), on, chosen)

    def test_words_and_whole_numbers_from_api_clients(self):
        switch, count = {"kind": "BOOLEAN", "default": True}, {"kind": "INT", "default": 20}
        for word in ("false", "False", "0", "off", "no", ""):
            self.assertIs(ct.option_value(switch, word), False, word)
        for word in ("true", "1", "on"):
            self.assertIs(ct.option_value({**switch, "default": False}, word), True, word)
        self.assertEqual(ct.option_value(count, "12.0"), 12)
        self.assertEqual(ct.option_value(count, str(2**63 + 1)), 2**63 + 1)
        self.assertEqual(ct.option_value(count, float("inf")), 20)


class ConditioningTests(unittest.TestCase):
    def graph(self):
        text = {"class_type": "CLIPTextEncode"}
        pair = {"positive": ["2", 0], "negative": ["6", 0]}
        return {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {}},
            "2": {**text, "inputs": {"clip": ["1", 1], "text": "a fox"}},
            "6": {**text, "inputs": {"clip": ["1", 1], "text": "blurry"}},
            "7": {"class_type": "ControlNetApplyAdvanced", "inputs": pair},
            "8": {
                "class_type": "InpaintModelConditioning",
                "inputs": {"positive": ["7", 0], "negative": ["7", 1]},
            },
            "3": sampler(model=["1", 0], positive=["8", 0], negative=["8", 1], cfg=4),
            "4": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["1", 2]}},
            "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0]}},
        }

    def test_faces_are_drawn_from_the_words_not_the_whole_pictures_guide(self):
        prompt = self.graph()
        ct._use_face_detail(prompt, {"seed": 8})
        faces = prompt["rf:faces"]["inputs"]
        self.assertEqual((faces["positive"], faces["negative"]), (["rf:face-prompt", 0], ["6", 0]))
        self.assertTrue(prompt["rf:face-prompt"]["inputs"]["text"].startswith("a fox"))
        self.assertEqual(prompt["3"]["inputs"]["positive"], ["8", 0])

    def test_the_refiners_encoder_does_not_hide_the_main_one(self):
        prompt = self.graph()
        prompt["rf:refiner-positive"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["rf:refiner", 1], "text": "a fox"},
        }
        folders = SimpleNamespace(get_filename_list=lambda _folder: ["style.safetensors"])
        with (
            patch.dict(sys.modules, {"folder_paths": folders}),
            patch.object(ct, "_trains_text_encoder", return_value=True),
            patch.object(ct, "_loaded_model_blocks", return_value=0),
        ):
            ct.add_loras(prompt, "1", [{"name": "style.safetensors", "weight": 1}])
        self.assertEqual(prompt["rf-lora-0"]["class_type"], "LoraLoader")
        self.assertEqual(prompt["2"]["inputs"]["clip"], ["rf-lora-0", 1])
        self.assertEqual(prompt["rf:refiner-positive"]["inputs"]["clip"], ["rf:refiner", 1])


class KeptAnswerTests(unittest.TestCase):
    def test_a_missing_node_is_not_kept_for_the_next_start(self):
        from ruinedfooocus.core import remembered

        document = {"nodes": [{"id": 1, "type": "SaveImage", "inputs": []}]}
        save = type("Save", (), {"OUTPUT_NODE": True, "INPUT_TYPES": dict})
        with self.assertRaises(wt.MissingNode):
            wt.Converter(document, {})._emit(wt._Scope(document, ""), document["nodes"][0])
        flow = wt.convert(document, {"SaveImage": save})
        state = {"file": Path("answers.json"), "stamp": "s", "answers": {}, "timer": object()}
        gone = wt.MissingNode("node KSampler is not available in this ComfyUI")
        with patch.dict(remembered._state, state):
            with patch.object(ct, "workflow", side_effect=gone):
                self.assertRaises(ValueError, ct._kind_or_error, "t", False)
                self.assertEqual(ct.option_names("t"), [])
            self.assertEqual(remembered._state["answers"], {})
            with patch.object(ct, "workflow", return_value=flow):
                self.assertEqual(ct._kind_or_error("t", False), ["image", None])
            # What is true of the workflow itself is kept.
            with patch.object(ct, "workflow", side_effect=wt.TemplateError("only text")):
                self.assertEqual(ct._kind_or_error("u", False), [None, "only text"])
            self.assertEqual(len(remembered._state["answers"]), 2)


class StagedInputTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.input = self.root / "input"
        self.input.mkdir()

    def test_the_same_picture_has_the_same_name_and_loses_nothing(self):
        picture = Image.effect_noise((40, 30), 60).convert("RGB")
        one = ct.stage_image(picture, self.input)
        self.assertEqual(ct.stage_image(picture.copy(), self.input), one)
        with Image.open(one) as saved:
            self.assertEqual(saved.tobytes(), picture.tobytes())
        others = (picture.rotate(180), picture.convert("RGBA"), picture.resize((30, 40)))
        self.assertEqual(len({one, *(ct.stage_image(item, self.input) for item in others)}), 4)

    def test_validation_writes_no_picture(self):
        picture = Image.new("RGB", (64, 64))
        path = ct.stage_image(picture, self.input, check=True)
        self.assertEqual(path.stat().st_size, 0)
        self.assertNotEqual(path, ct.stage_image(picture, self.input))

    def test_a_video_keeps_its_name_and_removing_it_leaves_the_original(self):
        video = self.root / "clip.mp4"
        video.write_bytes(b"frames")
        one = ct.stage_file(video, self.input, ".mp4")
        self.assertEqual(ct.stage_file(video, self.input, ".mp4"), one)
        self.assertEqual(one.read_bytes(), b"frames")
        one.unlink()
        self.assertEqual(video.read_bytes(), b"frames")
        with patch("os.link", side_effect=OSError("another drive")):
            self.assertEqual(ct.stage_file(video, self.input, ".mp4").read_bytes(), b"frames")
        self.assertEqual(ct.stage_file(video, self.input, ".mp4", check=True).stat().st_size, 0)
        self.assertEqual(video.read_bytes(), b"frames")

    def test_an_edits_files_are_removed_and_named_alike_for_the_next_picture(self):
        data = {"input_image": Image.effect_noise((64, 64), 40).convert("RGB")}
        folders = SimpleNamespace(get_input_directory=lambda: str(self.input))
        names = []
        with (
            patch.dict(sys.modules, {"folder_paths": folders}),
            patch.object(ct, "edit_request", return_value=True),
            patch.object(ct, "control_request", return_value=None),
            patch.object(ct, "limited_edit", return_value=None),
        ):
            for check in (True, False, False):
                with ct.staged_sources(data, check=check) as staged:
                    names.append(staged[ct.EDIT_KEY][0])
                    size = (self.input / names[-1]).stat().st_size
                    self.assertEqual(size == 0, check)
        self.assertEqual(names[1], names[2])
        self.assertEqual(list(self.input.iterdir()), [])


class OpenVinoLoraTests(unittest.TestCase):
    def test_a_lora_kept_for_its_text_half_loads_no_second_denoiser(self):
        def lora(model, clip):
            inputs = {"model": model, "clip": clip, "lora_name": "l", "strength_model": 1}
            return {"class_type": "LoraLoader", "inputs": inputs}

        prompt = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "a"}},
            "2": lora(["1", 0], ["1", 1]),
            "3": lora(["2", 0], ["2", 1]),
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 1], "text": "x"}},
            "5": sampler(model=["3", 0], positive=["4", 0]),
        }
        before = json.dumps(prompt)
        found = ("1", {"folder": "checkpoints", "name": "a"}, [])
        with patch.object(openvino_image, "static_source", return_value=found):
            graph, _ = openvino_image.accelerated_prompt(prompt, general=False)
        self.assertEqual(graph["1"]["class_type"], openvino_image.CHECKPOINT_NODE)
        self.assertEqual(graph["2"]["inputs"]["model"], ["6", 0])
        self.assertEqual(graph["2"]["inputs"]["clip"], ["1", 1])
        self.assertEqual(json.dumps(prompt), before)
        # Another node that runs the LoRA's model still gets the checkpoint's own.
        prompt["8"] = {"class_type": "OtherModelUser", "inputs": {"model": ["2", 0]}}
        with patch.object(openvino_image, "static_source", return_value=found):
            graph, _ = openvino_image.accelerated_prompt(prompt, general=False)
        self.assertEqual(graph["1"]["class_type"], "CheckpointLoaderSimple")
        self.assertEqual(graph["2"]["inputs"]["model"], ["1", 0])


if __name__ == "__main__":
    unittest.main()
