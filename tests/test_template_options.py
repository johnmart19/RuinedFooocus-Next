import json
import sys
from contextlib import contextmanager

"""Create's Model options come from the selected model's ComfyUI template inputs."""

from pathlib import Path
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy.workflow_templates import Control, Workflow
from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.features.generation import template_options as ui


@contextmanager
def stand_in_module(name, module):
    """Replace one sys.modules entry; patch.dict would also drop every module
    imported meanwhile, breaking later imports in the same process."""
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = module
    try:
        yield module
    finally:
        if previous is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


PROMPT = {
    "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "x", "clip": ["9", 0]}},
    "2": {"class_type": "KSampler", "inputs": {"positive": ["1", 0], "seed": 1}},
    "3": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}},
    "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "t.safetensors"}},
    "5": {"class_type": "TextGenerate", "inputs": {"max_length": 512}},
    "6": {"class_type": "KSampler", "inputs": {"sampler_name": "euler"}},
    "7": {"class_type": "Mode", "inputs": {"mode": "fast"}},
    "8": {"class_type": "ModelPatchLoader", "inputs": {"name": "patch.safetensors"}},
}
CONTROLS = [
    Control("text", "1", "text", "x", label="prompt", kind="STRING"),
    Control("seed", "2", "seed", 1, kind="INT"),
    Control("value", "3", "value", False, label="turbo_mode", kind="BOOLEAN"),
    Control("lora", "4", "lora_name", "t.safetensors", kind="COMBO", options={"choices": ["t"]}),
    Control(
        "max_length",
        "5",
        "max_length",
        512,
        label="LLM_max_token",
        kind="INT",
        options={"min": 1, "max": 4096, "tooltip": "Token budget"},
    ),
    Control("mode", "7", "mode", "fast", kind="COMBO", options={"choices": ["fast", "full"]}),
    Control(
        "name",
        "8",
        "name",
        "patch.safetensors",
        kind="COMBO",
        options={"choices": ["patch.safetensors"]},
    ),
]


class TemplateOptionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(ct, "workflow", return_value=Workflow(PROMPT, CONTROLS, list(PROMPT)))
        )

    def test_only_template_features_are_options(self):
        options = ct.options("t")
        self.assertEqual([option["name"] for option in options], ["value", "max_length", "mode"])
        self.assertEqual(options[0]["label"], "Turbo mode")
        self.assertEqual(options[1]["label"], "LLM max token")
        self.assertEqual((options[1]["min"], options[1]["max"]), (1, 4096))
        self.assertEqual(options[1]["info"], "Token budget")
        self.assertEqual(options[2]["choices"], ["fast", "full"])

    def test_values_are_coerced_to_the_comfyui_schema(self):
        by_name = {option["name"]: option for option in ct.options("t")}
        self.assertIs(ct.option_value(by_name["value"], 1), True)
        self.assertEqual(ct.option_value(by_name["max_length"], 99999), 4096)
        self.assertEqual(ct.option_value(by_name["max_length"], "bad"), 512)
        self.assertEqual(ct.option_value(by_name["mode"], "full"), "full")
        self.assertEqual(ct.option_value(by_name["mode"], "other"), "fast")

    def test_ui_components_follow_the_option_kind(self):
        with (
            patch.object(ct, "mode_templates", return_value=[("Text to Image", "t")]),
            patch.object(ct, "modes", return_value=["Text to Image"]),
            patch.object(ct, "model_workflows", return_value=[("t", "T", 0)]),
        ):
            payload = ui.build_model_template_payload("m.safetensors")
        opts = {opt["name"]: opt for opt in payload["options"]}
        self.assertEqual(opts["value"]["kind"], "BOOLEAN")
        self.assertEqual(opts["max_length"]["kind"], "INT")
        self.assertEqual((opts["max_length"]["min"], opts["max_length"]["max"]), (1, 4096))
        self.assertEqual(opts["mode"]["kind"], "COMBO")
        self.assertEqual(opts["mode"]["choices"], ["fast", "full"])

    def test_each_template_run_mode_lists_its_own_options(self):
        modes = [("Text to Image", "t"), ("Image Edit", "e")]
        with (
            patch.object(ct, "mode_templates", return_value=modes),
            patch.object(
                ct, "options", side_effect=lambda template: ["o"] if template == "t" else []
            ),
        ):
            self.assertEqual(
                ui.template_options("model.safetensors"), [("Text to Image", "t", ["o"])]
            )
        self.assertEqual(ui.template_options(None), [])

    def test_modes_come_from_the_class_templates_tags(self):
        index = {"a": {"tags": ["Image", "Image Edit"]}, "b": {"tags": ["Text to Image"]}}
        with (
            patch.object(ct, "_resolve", return_value="m"),
            patch.object(ct, "native_class", return_value="X"),
            patch.object(ct, "template_index", return_value=index),
            patch(
                "ruinedfooocus.backends.comfy.template_classes.templates_for",
                return_value=["a", "b"],
            ),
        ):
            self.assertEqual(ct.modes("m"), ["Text to Image", "Image Edit"])

    def test_an_option_shared_by_modes_is_one_control(self):
        magic = dict(name="magic", label="Magic prompt", kind="BOOLEAN", default=True)
        entries = ui.merged(
            [
                ("Text to Image", "t2i", [magic]),
                ("Image Edit", "edit", [dict(magic, name="magic_edit")]),
            ]
        )
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0][1], [("t2i", "magic"), ("edit", "magic_edit")])
        self.assertEqual(entries[0][2], ["Text to Image", "Image Edit"])

    def test_settings_with_different_defaults_stay_apart_with_their_dependents(self):
        # Krea 2: prompt enhance is on for text to image, off for style reference;
        # each token limit depends on its own template's switch.
        def krea(default, switch):
            return [
                dict(name=switch, label="Prompt enhance", kind="BOOLEAN", default=default),
                dict(
                    name="7.max_tokens",
                    label="Llm max token",
                    kind="INT",
                    default=512,
                    requires_all=[{"key": switch, "value": True}],
                ),
            ]

        entries = ui.merged(
            [
                ("Text to Image", "t2i", krea(True, "value_1")),
                ("Image Edit", "style", krea(False, "value")),
            ]
        )
        self.assertEqual(
            sorted(targets for _, targets, _ in entries),
            [
                [("style", "7.max_tokens")],
                [("style", "value")],
                [("t2i", "7.max_tokens")],
                [("t2i", "value_1")],
            ],
        )
        defaults = {targets[0]: option["default"] for option, targets, _ in entries}
        self.assertEqual(defaults[("t2i", "value_1")], True)
        self.assertEqual(defaults[("style", "value")], False)

    def test_settings_with_different_limits_stay_apart(self):
        length = dict(name="max_length", label="Max length", kind="INT", default=4096, max=8192)
        entries = ui.merged(
            [
                ("Text to Image", "t2i", [length]),
                ("Image Edit", "edit", [dict(length, default=8192)]),
            ]
        )
        self.assertEqual(len(entries), 2)

    def test_a_setting_kept_apart_is_named_by_its_mode(self):
        groups = [
            (
                "Text to Image",
                "t2i",
                [dict(name="a", label="Prompt enhance", kind="BOOLEAN", default=True)],
            ),
            (
                "Image Edit",
                "edit",
                [dict(name="b", label="Prompt enhance", kind="BOOLEAN", default=False)],
            ),
        ]
        with (
            patch.object(ui, "template_options", return_value=groups),
            patch.object(ui, "model_modes", return_value=["Text to Image", "Image Edit"]),
            patch.object(ui, "workflow_choices", return_value=[]),
        ):
            payload = ui.build_model_template_payload("krea2.safetensors")
        labels = {
            o["targets"][0]["template"]: (o["label"], o["default"]) for o in payload["options"]
        }
        self.assertEqual(labels["t2i"][1], True)
        self.assertEqual(labels["edit"][1], False)
        self.assertNotEqual(labels["t2i"][0], labels["edit"][0])
        self.assertTrue(labels["t2i"][0].startswith("Prompt enhance ("))


class AdvancedOptionTests(unittest.TestCase):
    def test_model_specific_node_settings_are_advanced_options(self):
        prompt = {
            "1": {"class_type": "KSampler", "inputs": {"seed": 1, "cfg": 7.0, "model": ["9", 0]}},
            "2": {
                "class_type": "Ideogram46Snapback",
                "inputs": {"blur": 8.0, "shade_match": True, "image": ["3", 0]},
            },
        }
        schemas = {"blur": ("FLOAT", {"min": 0, "max": 64}), "shade_match": ("BOOLEAN", {})}
        with patch.object(
            ct.wt, "widget_schema", side_effect=lambda cls, widget: schemas.get(widget, ("", {}))
        ):
            advanced = ct._advanced_options(Workflow(prompt, [], ["2"]), set())
        self.assertEqual([option["name"] for option in advanced], ["2.blur", "2.shade_match"])
        self.assertTrue(all(option["advanced"] for option in advanced))
        self.assertEqual(advanced[0]["max"], 64)

    def test_media_options_hide_what_create_sets_and_show_free_text(self):
        # ACE Step: tags is the prompt, lyrics is free text; Save/fps/length are set
        # by RF or by Create's own controls.
        prompt = {
            "1": {"class_type": "KSampler", "inputs": {"seed": 1, "model": ["9", 0]}},
            "14": {
                "class_type": "TextEncodeAceStepAudio",
                "inputs": {"tags": "rock", "lyrics": "", "lyrics_strength": 1.0, "clip": ["9", 1]},
            },
            "57": {"class_type": "CreateVideo", "inputs": {"fps": 24.0, "images": ["8", 0]}},
            "58": {
                "class_type": "SaveAudioAdvanced",
                "inputs": {"filename_prefix": "audio/ComfyUI", "audio": ["8", 0]},
            },
            "80": {"class_type": "LoadVideo", "inputs": {"file": "clip.mp4"}},
        }
        schemas = {
            "tags": ("STRING", {"multiline": True}),
            "lyrics": ("STRING", {"multiline": True}),
            "lyrics_strength": ("FLOAT", {}),
            "fps": ("FLOAT", {}),
            "filename_prefix": ("STRING", {}),
            "file": ("COMBO", {"choices": ["clip.mp4"]}),
        }
        with patch.object(
            ct.wt, "widget_schema", side_effect=lambda cls, widget: schemas.get(widget, ("", {}))
        ):
            tags = Control("tags", "14", "tags", "rock", kind="STRING")
            options = ct._advanced_options(Workflow(prompt, [tags], ["58"]), set())
        names = {option["name"]: option for option in options}
        self.assertEqual(set(names), {"14.lyrics", "14.lyrics_strength"})
        self.assertFalse(names["14.lyrics"]["advanced"])
        self.assertTrue(names["14.lyrics_strength"]["advanced"])

    def test_a_music_models_description_is_the_prompt(self):
        for widget in ("caption", "style"):
            prompt = {
                "1": {"class_type": "MusicTextEncode", "inputs": {widget: "", "lyrics": ""}},
                "2": {"class_type": "ImageCaption", "inputs": {widget: ""}},
            }
            with self.subTest(widget):
                music = Control(widget, "1", widget, "", kind="STRING")
                other = Control("other", "2", widget, "", kind="STRING")
                found = ct.roles(Workflow(prompt, [other, music], ["1"]))
                self.assertIs(found["positive"], music)

    def test_detector_batches_are_limited_unless_the_user_sets_them(self):
        prompt = {
            "1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 8, "width": 64}},
            "2": {"class_type": "SDPoseKeypointExtractor", "inputs": {"batch_size": 16}},
            "3": {"class_type": "SDPoseKeypointExtractor", "inputs": {"batch_size": 2}},
        }
        ct._limit_node_batches(prompt, {})
        self.assertEqual(prompt["1"]["inputs"]["batch_size"], 8)  # RF's image count
        self.assertEqual(prompt["2"]["inputs"]["batch_size"], ct.NODE_BATCH_LIMIT)
        self.assertEqual(prompt["3"]["inputs"]["batch_size"], 2)
        prompt["2"]["inputs"]["batch_size"] = 16
        ct._limit_node_batches(prompt, {"2.batch_size": 16})
        self.assertEqual(prompt["2"]["inputs"]["batch_size"], 16)

    def test_api_choices_match_labels_without_case_or_parentheses(self):
        self.assertEqual(ct._option_key("Magic prompt (rewrite the prompt)"), "magic prompt")


class UnpromotedRoleTests(unittest.TestCase):
    PLAIN = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "pos", "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "neg", "clip": ["4", 1]}},
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 1,
                "steps": 20,
                "cfg": 8,
                "sampler_name": "euler",
                "scheduler": "normal",
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
                "model": ["4", 0],
            },
        },
    }

    def test_a_plain_graph_exposes_every_role_on_its_single_nodes(self):
        found = ct.roles(Workflow(self.PLAIN, [], ["3"]))
        self.assertEqual(
            {role: (control.node, control.widget) for role, control in found.items()},
            {
                "positive": ("6", "text"),
                "negative": ("7", "text"),
                "seed": ("3", "seed"),
                "steps": ("3", "steps"),
                "cfg": ("3", "cfg"),
                "sampler_name": ("3", "sampler_name"),
                "scheduler": ("3", "scheduler"),
                "width": ("5", "width"),
                "height": ("5", "height"),
                "model": ("4", "ckpt_name"),
            },
        )

    def test_two_samplers_keep_the_template_values_and_linked_sizes_are_settable(self):
        prompt = dict(self.PLAIN)
        prompt["8"] = dict(prompt["3"], inputs=dict(prompt["3"]["inputs"]))
        prompt["5"] = {
            "class_type": "EmptyFlux2LatentImage",
            "inputs": {"width": ["9", 0], "height": ["9", 1]},
        }
        # Both samplers run (both feed the saved output).
        prompt["10"] = {"class_type": "SaveImage", "inputs": {"a": ["3", 0], "b": ["8", 0]}}
        found = ct.roles(Workflow(prompt, [], ["10"]))
        self.assertNotIn("steps", found)
        self.assertNotIn("cfg", found)
        self.assertEqual((found["width"].node, found["height"].node), ("5", "5"))

    def test_a_second_sampler_that_does_not_run_does_not_hide_sampling(self):
        # SenseNova: a disabled branch holds a second sampler; one runs.
        prompt = dict(self.PLAIN)
        prompt["8"] = dict(prompt["3"], inputs=dict(prompt["3"]["inputs"]))
        found = ct.roles(Workflow(prompt, [], ["3"]))
        self.assertEqual((found["steps"].node, found["cfg"].node), ("3", "3"))

    def test_scheduler_steps_and_sampler_custom_cfg_are_read(self):
        prompt = {
            "1": {"class_type": "LTXVScheduler", "inputs": {"steps": 30, "max_shift": 2.0}},
            "2": {
                "class_type": "SamplerCustom",
                "inputs": {"cfg": 3.0, "sigmas": ["1", 0], "noise_seed": 1},
            },
            "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
        }
        found = ct.roles(Workflow(prompt, [], ["3"]))
        self.assertEqual((found["steps"].node, found["cfg"].node), ("1", "2"))
        self.assertEqual(ct.sampling_used(prompt)["cfg"], 3.0)

    def test_a_promoted_seed_box_feeding_the_samplers_is_the_seed(self):
        # SenseNova: two samplers whose seeds are computed from one promoted int box;
        # turbo and normal steps are boxes behind a promoted switch.
        prompt = {
            "1": {"class_type": "PrimitiveInt", "inputs": {"value": 42}},
            "2": {"class_type": "ComfyMathExpression", "inputs": {"values.b": ["1", 0]}},
            "3": {"class_type": "KSampler", "inputs": {"seed": ["2", 0], "steps": ["6", 0]}},
            "4": {"class_type": "KSampler", "inputs": {"seed": ["2", 0], "steps": 20}},
            "5": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}},
            "6": {
                "class_type": "ComfySwitchNode",
                "inputs": {"switch": ["5", 0], "on_true": ["7", 0], "on_false": ["8", 0]},
            },
            "7": {"class_type": "PrimitiveInt", "inputs": {"value": 8}},
            "8": {"class_type": "PrimitiveInt", "inputs": {"value": 50}},
        }
        controls = [
            Control("seed_box", "1", "value", 42, label="Int (Seed)", kind="INT"),
            Control("turbo", "5", "value", False, label="Turbo Mode?", kind="BOOLEAN"),
            Control("fast", "7", "value", 8, label="Int (Steps)", kind="INT"),
            Control("slow", "8", "value", 50, label="Int (Steps)", kind="INT"),
        ]
        flow = Workflow(prompt, controls, ["3"])
        self.assertEqual(ct.roles(flow)["seed"].node, "1")
        with patch.object(ct, "workflow", return_value=flow):
            labels = [option["label"] for option in ct.options("t")]
        self.assertEqual(labels, ["Turbo mode?", "Steps (Turbo mode on)", "Steps (Turbo mode off)"])

    def test_template_roles_list_what_the_template_takes(self):
        with (
            patch.object(ct, "template_for", return_value="t"),
            patch.object(ct, "workflow", return_value=Workflow(self.PLAIN, [], ["3"])),
        ):
            self.assertIn("negative", ct.template_roles("m.safetensors"))

    def test_sampling_rows_follow_what_the_template_takes(self):
        from types import SimpleNamespace

        from ruinedfooocus.features.models import sampling_table

        settings = SimpleNamespace(
            CUSTOM_PERFORMANCE="Own settings",
            MODEL_PERFORMANCE="Model Defaults",
            performance_options={},
            control_options=lambda *a, **k: {},
            model_recommendations=SimpleNamespace(
                details=lambda *a, **k: {}, family_details=lambda *a, **k: {}
            ),
        )
        with patch.object(
            ct, "template_roles", return_value=frozenset({"positive", "sampler_name", "seed"})
        ):
            payload = sampling_table.build_sampling_table_payload(
                settings, "Own settings", "X", "m.safetensors", {}, ["euler"], ["normal"]
            )
        keys = [row["key"] for row in payload["rows"]]
        self.assertEqual(keys, ["sampler_name"])
        with (
            patch.object(ct, "template_roles", return_value={"steps"}) as roles,
            patch.object(ct, "template_sampling", return_value={"custom_steps": 12}) as defaults,
        ):
            picked = sampling_table.build_sampling_table_payload(
                settings, "Model Defaults", "X", "m.safetensors", {}, [], [], workflow="edit"
            )
        roles.assert_called_once_with("m.safetensors", "edit")
        defaults.assert_called_once_with("m.safetensors", "edit")
        self.assertEqual([(r["key"], r["value"]) for r in picked["rows"]], [("custom_steps", 12)])


class EditTemplateTests(unittest.TestCase):
    def test_edit_template_uses_the_most_images_supplied_then_usage(self):
        from ruinedfooocus.backends.comfy import template_classes

        index = {
            "one": {"tags": ["Image Edit"], "usage": 900},
            "two": {"tags": ["Image Edit"], "usage": 10},
            "t2i": {"tags": ["Text to Image"], "usage": 9999},
        }
        loaders = {"one": ("5",), "two": ("5", "6"), "t2i": ()}
        with (
            patch.object(ct, "template_index", return_value=index),
            patch.object(ct, "_resolve", side_effect=lambda model: model),
            patch.object(ct, "native_class", return_value="Ideogram46"),
            patch.object(template_classes, "templates_for", return_value=sorted(index)),
            patch.object(ct, "image_loaders", side_effect=lambda t: loaders[t]),
        ):
            self.assertEqual(ct.edit_template_for("m", 1), "one")
            self.assertEqual(ct.edit_template_for("m", 2), "two")
            self.assertEqual(ct.edit_template_for("m", 0), None)

    def test_weights_are_removed_only_for_encoders_that_read_them_as_text(self):
        from ruinedfooocus.backends.comfy import template_classes, text_weights

        data = dict(positive_prompt="a (red cat:1.5), \\(sign\\)", negative_prompt="(blur:1.2)")
        for reads, positive, negative in (
            (True, "a (red cat:1.5), \\(sign\\)", "(blur:1.2)"),
            (False, "a red cat, (sign)", "blur"),
        ):
            with (
                self.subTest(reads=reads),
                patch.object(
                    ct,
                    "workflow",
                    return_value=Workflow(dict(UnpromotedRoleTests.PLAIN), [], ["3"]),
                ),
                patch.object(ct, "_relative", return_value="m.safetensors"),
                patch.object(ct.wt, "prune", side_effect=lambda graph, outputs: graph),
                patch.object(template_classes, "load", return_value={"t": {"class": "X"}}),
                patch.object(text_weights, "honours_weights", return_value=reads),
            ):
                bound, _ = ct.compose("t", "m.safetensors", dict(data))
            self.assertEqual(bound["6"]["inputs"]["text"], positive)
            self.assertEqual(bound["7"]["inputs"]["text"], negative)

    def test_edits_bind_staged_images_in_order_and_keep_the_source_size(self):
        from PIL import Image

        prompt = dict(UnpromotedRoleTests.PLAIN)
        prompt["20"] = {"class_type": "LoadImage", "inputs": {"image": "example.png"}}
        prompt["21"] = {"class_type": "LoadImage", "inputs": {"image": "example2.png"}}
        flow = Workflow(prompt, [], ["3"])
        ct.image_loaders.cache_clear()
        self.addCleanup(ct.image_loaders.cache_clear)
        data = dict(
            positive_prompt="make it blue",
            width=640,
            height=480,
            input_image=Image.new("RGB", (8, 8)),
            controlnet={"type": "edit"},
        )
        import tempfile
        from types import SimpleNamespace

        directory = self.enterContext(tempfile.TemporaryDirectory())
        with (
            patch.object(ct, "workflow", return_value=flow),
            patch.object(ct, "_relative", return_value="m.safetensors"),
            patch.object(ct.wt, "prune", side_effect=lambda graph, outputs: graph),
            patch.object(ct, "edit_request", return_value=True),
            stand_in_module("folder_paths", SimpleNamespace(get_input_directory=lambda: directory)),
        ):
            with ct.staged_sources(data) as staged:
                names = staged[ct.EDIT_KEY]
                self.assertEqual(len(names), 1)
                self.assertTrue((Path(directory) / names[0]).is_file())
                bound, _ = ct.compose("t", "m.safetensors", staged)
            self.assertFalse((Path(directory) / names[0]).exists())
        self.assertEqual(bound["20"]["inputs"]["image"], names[0])
        # A spare image input repeats the last image given, never the template's
        # sample file (absent on a user's PC).
        self.assertEqual(bound["21"]["inputs"]["image"], names[0])
        self.assertEqual(bound["5"]["inputs"], {"width": 1024, "height": 1024})
        self.assertEqual(bound["6"]["inputs"]["text"], "make it blue")


if __name__ == "__main__":
    unittest.main()


class OptionBindingTests(unittest.TestCase):
    """Every listed option is written to its own node, whatever panel shows it."""

    PROMPT = {
        "1": {"class_type": "KSampler", "inputs": {"seed": 1, "positive": ["14", 0]}},
        "14": {
            "class_type": "TextEncodeAceStepAudio",
            "inputs": {"tags": "rock", "lyrics": "", "lyrics_strength": 1.0},
        },
        "20": {"class_type": "PrimitiveFloat", "inputs": {"value": 1.5}},
        "21": {"class_type": "PrimitiveFloat", "inputs": {"value": 3.0}},
        "30": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}},
        "31": {"class_type": "TextGenerateV2", "inputs": {"max_length": 256, "prompt": "x"}},
        "32": {
            "class_type": "ComfySwitchNode",
            "inputs": {"switch": ["30", 0], "on_true": ["31", 0], "on_false": ["14", 0]},
        },
        "40": {"class_type": "ContextWindowsManual", "inputs": {"context_length": 81}},
        "50": {
            "class_type": "SaveAudio",
            "inputs": {"audio": ["1", 0], "a": ["20", 0], "b": ["21", 0], "c": ["32", 0]},
        },
    }
    SCHEMAS = {
        "lyrics": ("STRING", {"multiline": True}),
        "lyrics_strength": ("FLOAT", {}),
        "max_length": ("INT", {"min": 1, "max": 4096}),
        "context_length": ("INT", {}),
    }

    def setUp(self):
        controls = [
            Control("tags", "14", "tags", "rock", label="prompt", kind="STRING"),
            Control("seed", "1", "seed", 1, kind="INT"),
            Control("Frame", "20", "value", 1.5, label="Frame Index (Second)", kind="FLOAT"),
            Control("Frame_21", "21", "value", 3.0, label="Frame Index (Second)", kind="FLOAT"),
            Control("enhance", "30", "value", False, label="Prompt enhance", kind="BOOLEAN"),
        ]
        flow = Workflow(self.PROMPT, controls, ["50"])
        self.enterContext(patch.object(ct, "workflow", return_value=flow))
        self.enterContext(
            patch.object(
                ct.wt,
                "widget_schema",
                side_effect=lambda cls, widget: self.SCHEMAS.get(widget, ("", {})),
            )
        )
        self.enterContext(patch.object(ct, "safe_template_kind", return_value="audio"))
        self.enterContext(patch.object(ct, "image_loaders", return_value=[]))

    def run_with(self, chosen):
        data = {"positive_prompt": "p", "seed": 1, ct.OPTIONS_KEY: chosen}
        return ct.compose_as_is("t", data, check=False)[0]

    def test_free_text_shown_with_the_main_options_reaches_its_node(self):
        lyrics = {option["name"]: option for option in ct.options("t")}["14.lyrics"]
        self.assertFalse(lyrics["advanced"])
        prompt = self.run_with({"14.lyrics": "la la"})
        self.assertEqual(prompt["14"]["inputs"]["lyrics"], "la la")
        self.assertEqual(prompt["14"]["inputs"]["lyrics_strength"], 1.0)

    def test_same_label_controls_stay_separate(self):
        labels = {option["name"]: option["label"] for option in ct.options("t")}
        self.assertNotEqual(labels["Frame"], labels["Frame_21"])
        prompt = self.run_with({"Frame": 2.0})
        self.assertEqual(prompt["20"]["inputs"]["value"], 2.0)
        self.assertEqual(prompt["21"]["inputs"]["value"], 3.0)

    def test_settings_behind_a_toggle_name_it_and_dead_nodes_are_hidden(self):
        by_name = {option["name"]: option for option in ct.options("t")}
        self.assertEqual(by_name["31.max_length"]["requires"], [{"key": "enhance", "value": True}])
        self.assertNotIn("requires", by_name["14.lyrics"])
        self.assertNotIn("40.context_length", by_name)
        prompt = self.run_with({"enhance": True, "31.max_length": 512})
        self.assertEqual(prompt["31"]["inputs"]["max_length"], 512)

    def test_merging_never_joins_two_controls_of_one_template(self):
        entries = ui.merged([("", "t", ct.options("t"))])
        self.assertTrue(all(len(targets) == 1 for _, targets, _ in entries))

    def test_a_toggle_on_the_switch_itself_stays_listed(self):
        prompt = {
            "1": {"class_type": "TextGenerateV2", "inputs": {"max_length": 256}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "x"}},
            "3": {
                "class_type": "ComfySwitchNode",
                "inputs": {"switch": False, "on_true": ["1", 0], "on_false": ["2", 0]},
            },
            "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}},
        }
        flow = Workflow(prompt, [Control("switch", "3", "switch", False, kind="BOOLEAN")], ["4"])
        with patch.object(ct, "workflow", return_value=flow):
            by_name = {option["name"]: option for option in ct.options("t")}
        self.assertIn("switch", by_name)
        self.assertEqual(by_name["1.max_length"]["requires"], [{"key": "switch", "value": True}])


class MixedChoiceTests(unittest.TestCase):
    def test_a_number_choice_sent_as_text_keeps_its_type(self):
        option = {"kind": "COMBO", "default": "auto", "choices": ["auto", 8, 10]}
        self.assertEqual(ct.option_value(option, "8"), 8)
        self.assertEqual(ct.option_value(option, 10), 10)
        self.assertEqual(ct.option_value(option, "12"), "auto")


class TemplateChoiceTests(unittest.TestCase):
    def test_custom_combo_choices_come_from_the_template(self):
        document = {
            "nodes": [
                {
                    "id": 1,
                    "type": "CustomCombo",
                    "widgets_values": ["Default", 1, "Quality", "Default", "Turbo", ""],
                    "inputs": [],
                    "outputs": [],
                }
            ],
            "links": [],
        }
        converter = ct.wt.Converter(document, {"CustomCombo": FakeCombo})
        converter._emit(converter.root, document["nodes"][0])
        self.assertEqual(converter.choices["1"], ["Quality", "Default", "Turbo"])

    def test_a_dynamic_choice_lists_its_inputs_and_fills_them_when_picked(self):
        class Node:
            @staticmethod
            def INPUT_TYPES():
                return {
                    "required": {
                        "mode": (
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    {"key": "off", "inputs": {"required": {}}},
                                    {
                                        "key": "on",
                                        "inputs": {
                                            "required": {
                                                "temperature": (
                                                    "FLOAT",
                                                    {"default": 0.7, "min": 0.0, "max": 2.0},
                                                )
                                            }
                                        },
                                    },
                                ]
                            },
                        )
                    }
                }

        kind, schema = ct.wt.widget_schema(Node, "mode")
        self.assertEqual((kind, schema["choices"]), ("COMBO", ["off", "on"]))
        kind, schema = ct.wt.widget_schema(Node, "mode.temperature")
        self.assertEqual((kind, schema["parent_choice"], schema["max"]), ("FLOAT", "on", 2.0))
        prompt = {"1": {"class_type": "Gen", "inputs": {"mode": "on"}}}
        with patch.object(ct, "_node_mappings", return_value=({"Gen": Node}, {})):
            ct._fill_dynamic_inputs(prompt)
        self.assertEqual(prompt["1"]["inputs"]["mode.temperature"], 0.7)


class FakeCombo:
    @staticmethod
    def INPUT_TYPES():
        return {"required": {"choice": (["x"], {})}}


class MaskInputTests(unittest.TestCase):
    def test_restoring_the_source_transparency_is_not_a_painted_mask(self):
        prompt = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
            "2": {
                "class_type": "JoinImageWithAlpha",
                "inputs": {"image": ["9", 0], "alpha": ["1", 1]},
            },
        }
        with (
            patch.object(ct, "workflow", return_value=Workflow(prompt, [], ["2"])),
            patch.object(ct, "image_loaders", return_value=("1",)),
        ):
            self.assertEqual(ct.mask_inputs("t"), {})
        prompt["2"] = {"class_type": "SetLatentNoiseMask", "inputs": {"mask": ["1", 1]}}
        with (
            patch.object(ct, "workflow", return_value=Workflow(prompt, [], ["2"])),
            patch.object(ct, "image_loaders", return_value=("1",)),
        ):
            self.assertEqual(ct.mask_inputs("t"), {"loader": True})


class SwitchSideTests(unittest.TestCase):
    """Each side of a switch names the state it needs, as SenseNova's turbo pair."""

    PROMPT = {
        "1": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}},
        "2": {"class_type": "PrimitiveInt", "inputs": {"value": 8}},
        "3": {"class_type": "PrimitiveInt", "inputs": {"value": 50}},
        "4": {
            "class_type": "ComfySwitchNode",
            "inputs": {"switch": ["1", 0], "on_true": ["2", 0], "on_false": ["3", 0]},
        },
        "5": {"class_type": "KSampler", "inputs": {"steps": ["4", 0], "seed": 1}},
    }

    def setUp(self):
        controls = [
            Control("Turbo Mode?", "1", "value", False, label="Turbo Mode?", kind="BOOLEAN"),
            Control("Int (Steps)", "2", "value", 8, label="Int (Steps)", kind="INT"),
            Control("Int (Setps)", "3", "value", 50, label="Int (Setps)", kind="INT"),
        ]
        flow = Workflow(self.PROMPT, controls, ["5"])
        self.enterContext(patch.object(ct, "workflow", return_value=flow))

    def test_both_sides_name_their_switch_state_and_the_typo_is_fixed(self):
        by_name = {option["name"]: option for option in ct.options("t")}
        self.assertEqual(
            by_name["Int (Steps)"]["requires"], [{"key": "Turbo Mode?", "value": True}]
        )
        self.assertEqual(
            by_name["Int (Setps)"]["requires_all"], [{"key": "Turbo Mode?", "value": False}]
        )
        self.assertNotIn("requires", by_name["Int (Setps)"])
        self.assertTrue(by_name["Int (Setps)"]["label"].startswith("Steps"))


class DynamicChoiceApplyTests(unittest.TestCase):
    class Render:
        @staticmethod
        def INPUT_TYPES():
            return {
                "required": {
                    "output": (
                        "COMFY_DYNAMICCOMBO_V3",
                        {
                            "options": [
                                {
                                    "key": "depth",
                                    "inputs": {
                                        "required": {
                                            "normalization": ("COMBO", {"default": "v2_style"})
                                        }
                                    },
                                },
                                {
                                    "key": "sky_mask",
                                    "inputs": {
                                        "required": {"colored": ("BOOLEAN", {"default": False})}
                                    },
                                },
                            ]
                        },
                    )
                }
            }

    def test_a_picked_choice_drops_the_old_inputs_and_keeps_edits_of_its_own(self):
        prompt = {
            "1": {
                "class_type": "DA3Render",
                "inputs": {"output": "depth", "output.normalization": "raw", "image": ["9", 0]},
            }
        }
        flow = Workflow(prompt, [Control("output", "1", "output", "depth", kind="COMBO")], ["1"])
        with patch.object(ct, "_node_mappings", return_value=({"DA3Render": self.Render}, {})):
            built = json.loads(json.dumps(prompt))
            ct._apply_values(built, flow, {}, {"output": "sky_mask"}, {"1.output.colored": True})
        self.assertEqual(
            built["1"]["inputs"], {"output": "sky_mask", "output.colored": True, "image": ["9", 0]}
        )


class NestedChoiceTests(unittest.TestCase):
    """SAM3D Body's BuildPoseFile: format -> mesh_style -> inputs that two styles share."""

    class PoseFile:
        @staticmethod
        def INPUT_TYPES():
            radius = ("FLOAT", {"default": 0.02})
            return {
                "required": {
                    "format": (
                        "COMFY_DYNAMICCOMBO_V3",
                        {
                            "options": [
                                {
                                    "key": "glb",
                                    "inputs": {
                                        "required": {
                                            "mesh_style": (
                                                "COMFY_DYNAMICCOMBO_V3",
                                                {
                                                    "options": [
                                                        {"key": "body_mesh", "inputs": {}},
                                                        {
                                                            "key": "openpose",
                                                            "inputs": {
                                                                "required": {
                                                                    "stick_radius_m": radius
                                                                }
                                                            },
                                                        },
                                                        {
                                                            "key": "scail",
                                                            "inputs": {
                                                                "required": {
                                                                    "stick_radius_m": radius,
                                                                    "face_style": (
                                                                        "COMBO",
                                                                        {"default": "full"},
                                                                    ),
                                                                }
                                                            },
                                                        },
                                                    ]
                                                },
                                            ),
                                            "bone_smooth_window": ("INT", {"default": 0}),
                                        }
                                    },
                                },
                                {
                                    "key": "bvh",
                                    "inputs": {"required": {"units": ("COMBO", {"default": "m"})}},
                                },
                            ]
                        },
                    )
                }
            }

    def shipped(self):
        return {
            "127": {
                "class_type": "BuildPoseFile",
                "inputs": {
                    "format": "glb",
                    "format.mesh_style": "scail",
                    "format.mesh_style.stick_radius_m": 0.022,
                    "format.mesh_style.face_style": "full",
                    "format.bone_smooth_window": 0,
                    "pose_data": ["130", 0],
                },
            }
        }

    def apply(self, values=None, advanced=None):
        prompt = self.shipped()
        flow = Workflow(prompt, [Control("format", "127", "format", "glb", kind="COMBO")], ["127"])
        with patch.object(
            ct, "_node_mappings", return_value=({"BuildPoseFile": self.PoseFile}, {})
        ):
            built = json.loads(json.dumps(prompt))
            ct._apply_values(built, flow, {}, values or {}, advanced or {})
        return built["127"]["inputs"]

    def test_the_shipped_nested_inputs_survive(self):
        self.assertEqual(self.apply(), self.shipped()["127"]["inputs"])

    def test_edits_inside_a_nested_choice_are_kept(self):
        inputs = self.apply(advanced={"127.format.mesh_style.stick_radius_m": 0.05})
        self.assertEqual(inputs["format.mesh_style.stick_radius_m"], 0.05)
        self.assertEqual(inputs["format.mesh_style.face_style"], "full")

    def test_another_nested_choice_drops_only_what_it_does_not_bring(self):
        inputs = self.apply(advanced={"127.format.mesh_style": "openpose"})
        # Untouched, it takes the new choice's default.
        self.assertEqual(inputs["format.mesh_style.stick_radius_m"], 0.02)
        self.assertNotIn("format.mesh_style.face_style", inputs)
        self.assertEqual(inputs["format.bone_smooth_window"], 0)

    def test_another_outer_choice_drops_the_whole_branch(self):
        inputs = self.apply(values={"format": "bvh"})
        self.assertEqual(inputs, {"format": "bvh", "format.units": "m", "pose_data": ["130", 0]})

    def test_conditions_name_every_choice_above_and_the_choices_that_bring_it(self):
        with patch.object(
            ct, "_node_mappings", return_value=({"BuildPoseFile": self.PoseFile}, {})
        ):
            _, schema = ct.wt.widget_schema(self.PoseFile, "format.mesh_style.stick_radius_m")
            found = ct._chain_condition("127", schema, {})
        self.assertEqual(found["requires_all"], [{"key": "127.format", "value": "glb"}])
        self.assertEqual(
            found["choice_any"],
            [
                {"key": "127.format.mesh_style", "value": "openpose"},
                {"key": "127.format.mesh_style", "value": "scail"},
            ],
        )


class ChoiceLimitTests(unittest.TestCase):
    """SAM3D: OpenPose and SCAIL both bring a stick radius, with their own limits."""

    class PoseFile:
        @staticmethod
        def INPUT_TYPES():
            def style(key, high, default):
                return {
                    "key": key,
                    "inputs": {
                        "required": {
                            "stick_radius_m": (
                                "FLOAT",
                                {"default": default, "min": 0.002, "max": high, "step": 0.001},
                            )
                        }
                    },
                }

            mesh = (
                "COMFY_DYNAMICCOMBO_V3",
                {"options": [style("openpose", 0.05, 0.008), style("scail", 0.1, 0.022)]},
            )
            return {
                "required": {
                    "format": (
                        "COMFY_DYNAMICCOMBO_V3",
                        {"options": [{"key": "glb", "inputs": {"required": {"mesh_style": mesh}}}]},
                    )
                }
            }

    def shipped(self):
        return {
            "127": {
                "class_type": "BuildPoseFile",
                "inputs": {
                    "format": "glb",
                    "format.mesh_style": "scail",
                    "format.mesh_style.stick_radius_m": 0.022,
                },
            }
        }

    def test_the_schema_lists_each_choices_limits(self):
        kind, schema = ct.wt.widget_schema(self.PoseFile, "format.mesh_style.stick_radius_m")
        self.assertEqual((kind, schema["min"], schema["max"]), ("FLOAT", 0.002, 0.1))
        self.assertEqual(
            [(v["chain"][-1][1], v["max"], v["default"]) for v in schema["variants"]],
            [("openpose", 0.05, 0.008), ("scail", 0.1, 0.022)],
        )

    def test_a_value_is_bounded_by_the_picked_choice(self):
        option = {
            "name": "127.format.mesh_style.stick_radius_m",
            "kind": "FLOAT",
            "default": 0.022,
            "min": 0.002,
            "max": 0.1,
            "variants": [
                {"when": [{"key": "127.format.mesh_style", "value": "openpose"}], "max": 0.05},
                {"when": [{"key": "127.format.mesh_style", "value": "scail"}], "max": 0.1},
            ],
        }
        scail = ct.variant_for(option, {"127.format.mesh_style": "scail"}.get)
        openpose = ct.variant_for(option, {"127.format.mesh_style": "openpose"}.get)
        self.assertEqual(ct.option_value(scail, 0.08), 0.08)
        self.assertEqual(ct.option_value(openpose, 0.08), 0.05)

    def apply(self, advanced):
        prompt = self.shipped()
        flow = Workflow(prompt, [], ["127"])
        with patch.object(
            ct, "_node_mappings", return_value=({"BuildPoseFile": self.PoseFile}, {})
        ):
            built = json.loads(json.dumps(prompt))
            ct._apply_values(built, flow, {}, {}, advanced)
        return built["127"]["inputs"]

    def test_an_untouched_input_takes_the_new_choices_default(self):
        inputs = self.apply({"127.format.mesh_style": "openpose"})
        self.assertEqual(inputs["format.mesh_style.stick_radius_m"], 0.008)
        # Set with the switch, it is kept; back on SCAIL, the shipped value stays.
        inputs = self.apply(
            {"127.format.mesh_style": "openpose", "127.format.mesh_style.stick_radius_m": 0.03}
        )
        self.assertEqual(inputs["format.mesh_style.stick_radius_m"], 0.03)
        self.assertEqual(self.apply({})["format.mesh_style.stick_radius_m"], 0.022)


class StructuredValueTests(unittest.TestCase):
    def test_shapes_are_checked_and_bad_values_fall_back(self):
        box = {"kind": "BOX", "default": {"x": 0, "y": 0, "width": 10, "height": 10}}
        self.assertEqual(
            ct.option_value(box, {"x": 4.4, "y": 2, "width": 50, "height": 60}),
            {"x": 4, "y": 2, "width": 50, "height": 60},
        )
        self.assertEqual(
            ct.option_value(box, {"x": -1, "y": 0, "width": 5, "height": 5}), box["default"]
        )
        colors = {"kind": "COLORS", "default": ["#000000"]}
        self.assertEqual(ct.option_value(colors, ["#112233"]), ["#112233"])
        self.assertEqual(ct.option_value(colors, ["red"]), ["#000000"])
        curve = {
            "kind": "CURVE",
            "default": {"points": [[0, 0], [1, 1]], "interpolation": "linear"},
        }
        got = ct.option_value(
            curve, {"points": [[1, 1], [0.5, 1.4], [0, 0]], "interpolation": "linear"}
        )
        self.assertEqual(got["points"], [[0.0, 0.0], [0.5, 1.0], [1.0, 1.0]])
        self.assertEqual(got["interpolation"], "linear")
        boxes = {"kind": "BOXES", "default": []}
        laid = ct.option_value(
            boxes,
            [{"x": 0, "y": 0, "width": 8, "height": 8, "metadata": {"type": "text", "text": "A"}}],
        )
        self.assertEqual(laid[0]["metadata"], {"type": "text", "text": "A", "palette": []})

    def test_a_list_value_is_written_wrapped(self):
        prompt = {"9": {"class_type": "BuildJsonPromptIdeogram", "inputs": {}}}
        flow = Workflow(prompt, [], ["9"])
        with patch.object(ct, "_node_mappings", return_value=({}, {})):
            ct._apply_values(prompt, flow, {}, {}, {"9.color_palette": ["#112233"]})
        self.assertEqual(prompt["9"]["inputs"]["color_palette"], {"__value__": ["#112233"]})


class SwitchNodeTests(unittest.TestCase):
    def flow(self, titles):
        prompt = {
            "1": {"class_type": "TextGenerateV2", "inputs": {"max_length": 256}},
            "2": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "x"}},
            "3": {
                "class_type": "ComfySwitchNode",
                "inputs": {"switch": True, "on_true": ["1", 0], "on_false": ["2", 0]},
            },
        }
        return Workflow(prompt, [], ["3"], {}, titles)

    def test_the_authors_title_names_the_switch(self):
        for title, label in (
            ("If/Else Switch (PE on/off)", "PE on/off"),
            ("Switch: Remove background", "Remove background"),
            ("Boolean (Enable Distill LoRA?)", "Enable Distill LoRA?"),
            ("Enable 4steps LoRA?", "Enable 4steps LoRA?"),
        ):
            self.assertEqual(ct._switch_label(self.flow({"3": title}), "3"), (label, None))

    def test_an_untitled_switch_says_what_each_side_uses(self):
        label, info = ct._switch_label(self.flow({"2": "Text (Prompt)"}), "3")
        self.assertEqual(label, "Switch")
        self.assertIn("Off: Text (Prompt)", info)


class EnumChoiceTests(unittest.TestCase):
    def test_enum_choice_keys_are_their_saved_values(self):
        import enum

        class ResizeType(str, enum.Enum):
            SCALE_BY = "scale by multiplier"

        self.assertEqual(ct.wt.choice_key(ResizeType.SCALE_BY), "scale by multiplier")
        self.assertEqual(ct.wt.choice_key("on"), "on")


class LongLabelTests(unittest.TestCase):
    def test_a_sentence_label_moves_to_the_info_text(self):
        options = [
            {
                "name": "resize_type.multiplier",
                "widget": "resize_type.multiplier",
                "label": "Scale factor (e.g., 2.0 doubles size, 0.5 halves size).",
                "info": "",
            },
            {"name": "steps", "widget": "value", "label": "Steps", "info": ""},
        ]
        short = ct._short_labels(options)
        self.assertEqual(short[0]["label"], "Multiplier")
        self.assertTrue(short[0]["info"].startswith("Scale factor"))
        self.assertEqual(short[1]["label"], "Steps")


class SwitchSelectorTests(unittest.TestCase):
    def test_a_node_that_computes_a_switch_is_no_toggle(self):
        # SenseNova: Review Image (node 3) decides switch 4, but only runs when the
        # promoted Self-correction box (node 1) turns its branch on.
        prompt = {
            "1": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}},
            "3": {"class_type": "SenseNovaConditioning", "inputs": {"task": "x"}},
            "4": {"class_type": "ComfySwitchNode", "inputs": {"switch": ["3", 3]}},
            "2": {"class_type": "ComfySwitchNode", "inputs": {"switch": ["1", 0]}},
            "5": {"class_type": "SaveImage", "inputs": {"a": ["2", 0], "b": ["4", 0]}},
        }
        found = ct._switch_inputs(prompt, ["5"])
        self.assertIn("1", found)
        self.assertNotIn("3", found)
