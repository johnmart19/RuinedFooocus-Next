"""Chat tools come from the loaded model's own chat template."""

import unittest

from ruinedfooocus.features.chat import model_profiles

TOOL_TEMPLATE = (
    "{% if tools %}{{ tools | tojson }}{% endif %}"
    "{% for m in messages %}{{ m.content }}"
    "{% if m.tool_calls %}{{ m.tool_calls | tojson }}{% endif %}{% endfor %}"
)
PLAIN_TEMPLATE = "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"


def _detect(template, values=None, artifact=None, parameters=None):
    return model_profiles.initialized_image_tools(
        artifact,
        values or {},
        template,
        initialized=True,
        resources=(("model.gguf", 1, 2),),
        vision=False,
        parameters=parameters,
    )


class TemplateToolTests(unittest.TestCase):
    def test_a_model_without_a_profile_gets_tools_from_its_template(self):
        found = _detect(TOOL_TEMPLATE)
        self.assertTrue(found["available"])
        self.assertTrue(found["binding"])

    def test_a_template_that_leaves_a_loop_early_keeps_its_tools(self):
        self.assertTrue(
            _detect(TOOL_TEMPLATE + "{% for m in messages %}{% break %}{% endfor %}")["available"]
        )

    def test_values_for_the_template_do_not_replace_it(self):
        given = {"llama_server_args": "--chat-template-kwargs '{\"a\": 1}'"}
        self.assertTrue(_detect(TOOL_TEMPLATE, given)["available"])

    def test_a_model_under_the_size_floor_gets_no_tools(self):
        found = _detect(TOOL_TEMPLATE, parameters=1_010_000_000)
        self.assertFalse(found["available"])
        self.assertIn("Too small", found["reason"])
        self.assertTrue(_detect(TOOL_TEMPLATE, parameters=1_730_000_000)["available"])
        # An unreadable size never takes tools away.
        self.assertTrue(_detect(TOOL_TEMPLATE, parameters=None)["available"])

    def test_the_parameter_count_comes_from_the_gguf_header(self):
        import tempfile
        from pathlib import Path

        import numpy
        from gguf import GGUFWriter

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.gguf"
            writer = GGUFWriter(str(path), "llama")
            writer.add_tensor("a.weight", numpy.zeros((4, 8), dtype=numpy.float32))
            writer.add_tensor("b.weight", numpy.zeros((3,), dtype=numpy.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            self.assertEqual(model_profiles.model_parameters(path), 35)
        self.assertIsNone(model_profiles.model_parameters(""))

    def test_a_template_without_tool_calls_gets_none(self):
        found = _detect(PLAIN_TEMPLATE)
        self.assertFalse(found["available"])
        self.assertIn("does not take tool calls", found["reason"])

    def test_a_custom_chat_template_keeps_tools_off(self):
        found = _detect(TOOL_TEMPLATE, {"llama_server_args": "--chat-template chatml"})
        self.assertFalse(found["available"])

    def test_the_binding_follows_the_loaded_files(self):
        first = _detect(TOOL_TEMPLATE)["binding"]
        other = model_profiles.initialized_image_tools(
            None,
            {},
            TOOL_TEMPLATE,
            initialized=True,
            resources=(("other.gguf", 1, 2),),
            vision=False,
        )["binding"]
        self.assertNotEqual(first, other)


if __name__ == "__main__":
    unittest.main()


class TemplateReasoningTests(unittest.TestCase):
    EFFORTS = (
        "{% set e = reasoning_effort | default('high') %}"
        "{% if e not in ('low', 'medium', 'high', 'none') %}{{ raise_exception('bad') }}{% endif %}"
        "effort={{ e }}{% for m in messages %}{{ m.content }}{% endfor %}"
    )
    SWITCH = "{% if enable_thinking %}<think>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"
    # Qwen4 rejects enable_thinking=False together with an effort.
    BOTH = (
        "{% set t = enable_thinking | default(none) %}{% set e = reasoning_effort | default(none) %}"
        "{% if t is false and e is not none %}{{ raise_exception('Conflicting') }}{% endif %}"
        "{% if e is not none and e not in ('low', 'high', 'off') %}{{ raise_exception('bad') }}{% endif %}"
        "{{ t }}{{ e }}{% for m in messages %}{{ m.content }}{% endfor %}"
    )
    FREE_TEXT = (
        '{% if reasoning_effort is not defined %}{% set reasoning_effort = "medium" %}{% endif %}'
        "Reasoning: {{ reasoning_effort }}{% for m in messages %}{{ m.content }}{% endfor %}"
    )

    def test_named_efforts_and_off(self):
        choices = model_profiles.template_reasoning_choices(self.EFFORTS)
        self.assertEqual(choices["Low"], {"reasoning_effort": "low"})
        self.assertEqual(choices["Off"], {"reasoning_effort": "none"})
        self.assertNotIn("Xhigh", choices)

    def test_a_switch_only_template_maps_low_to_off(self):
        choices = model_profiles.template_reasoning_choices(self.SWITCH)
        self.assertEqual(model_profiles.chat_reasoning(choices, "low"), {"enable_thinking": False})
        self.assertEqual(model_profiles.chat_reasoning(choices, "high"), {"enable_thinking": True})

    def test_a_missing_level_takes_the_nearest(self):
        choices = model_profiles.template_reasoning_choices(self.BOTH)
        self.assertEqual(
            model_profiles.chat_reasoning(choices, "medium"), {"reasoning_effort": "high"}
        )

    def test_free_text_efforts_get_low_medium_high(self):
        choices = model_profiles.template_reasoning_choices(self.FREE_TEXT)
        self.assertEqual(sorted(choices), ["High", "Low", "Medium"])

    def test_least_thinking_never_sends_a_conflicting_pair(self):
        capability = model_profiles.initialized_reasoning(None, {}, self.BOTH, initialized=True)
        quiet = model_profiles.least_thinking(capability)
        model_profiles._render_template(self.BOTH, **quiet)  # does not raise
        self.assertEqual(len(quiet), 1)

    def test_chat_low_becomes_template_kwargs(self):
        capability = model_profiles.initialized_reasoning(None, {}, self.EFFORTS, initialized=True)
        client = model_profiles.ProfiledChatClient(
            object(), None, {}, template=self.EFFORTS, initialized=True, resources=(("m", 1),)
        )
        self.assertEqual(capability["control"], "template")
        state = client.reasoning_state({"reasoning_effort": "low"})
        self.assertEqual(state["template_kwargs"], {"reasoning_effort": "low"})
        self.assertNotIn(
            "reasoning_effort", client.parameters({"reasoning_effort": "low", "messages": []})
        )


class ModelChoiceTests(unittest.TestCase):
    def test_a_choice_names_the_model_and_family_once_and_maps_back(self):
        from ruinedfooocus.features.chat import image_tool_requests as requests

        models = [("WAI-Illustrious-17.safetensors", "SDXL"), ("anima.safetensors", "Anima")]
        self.assertEqual(requests.model_choice(*models[0]), "WAI-Illustrious-17 (SDXL, anime)")
        self.assertEqual(requests.chosen_model("anima (Anima, anime)", models), "anima.safetensors")
        self.assertEqual(requests.chosen_model("anima.safetensors", models), "anima.safetensors")
        self.assertIsNone(requests.chosen_model("other (SDXL)", models))


class ClosestChoiceTests(unittest.TestCase):
    def test_near_misses_map_to_the_listed_value(self):
        from ruinedfooocus.features.chat.image_tool_requests import _closest_choice

        models = ["anima-base-v1.0 (Anima)", "WAI-Illustrious-17 (SDXL)"]
        self.assertEqual(_closest_choice("anima-base-v1.0", models), models[0])
        self.assertEqual(_closest_choice("WAI-Illustrious-17.safetensors", models), models[1])
        self.assertEqual(_closest_choice(2, ["1", "2", "3"]), "2")
        self.assertEqual(_closest_choice("other", models), "other")
        self.assertIs(_closest_choice(True, ["1"]), True)


class ThinkingOverrideTests(unittest.TestCase):
    def test_a_requests_own_thinking_choice_replaces_the_saved_one(self):
        template = TemplateReasoningTests.BOTH
        client = model_profiles.ProfiledChatClient(
            object(),
            None,
            {"llm_chat_reasoning_mode": "On"},
            template=template,
            initialized=True,
            resources=(("m", 1),),
        )
        state = client.reasoning_state({"chat_template_kwargs": {"reasoning_effort": "off"}})
        self.assertEqual(state["template_kwargs"], {"reasoning_effort": "off"})


class EditorCostTests(unittest.TestCase):
    def test_the_quickest_editor_comes_first(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from ruinedfooocus.features.chat import image_tool_requests as requests

        sizes = {
            "boogu_image_edit.safetensors": 11.4,
            "mage_flow_edit_turbo.safetensors": 4.2,
            "flux-2-klein-9b-kv.safetensors": 9.8,
            "omnigen2_fp16.safetensors": 7.9,
        }
        files = SimpleNamespace(
            get_file=lambda kind, name: SimpleNamespace(
                stat=lambda: SimpleNamespace(st_size=int(sizes[name] * 2**30))
            )
        )
        with (
            patch("ruinedfooocus.app.state.models", files, create=True),
            patch(
                "ruinedfooocus.features.generation.comfy_templates.fast_options",
                return_value={},
            ),
        ):
            order = sorted(sizes, key=lambda name: requests._edit_cost(name, None))
        self.assertEqual(
            order[:2], ["mage_flow_edit_turbo.safetensors", "flux-2-klein-9b-kv.safetensors"]
        )
        self.assertEqual(order[-1], "boogu_image_edit.safetensors")

    def test_an_upscale_is_a_small_job(self):
        from types import SimpleNamespace

        from ruinedfooocus.app import api_runtime

        request = SimpleNamespace(name="process_image", arguments={"operation": "upscale"})
        self.assertLess(api_runtime._image_job_bytes(request, {}), 1 * 2**30)


class LeanToolTests(unittest.TestCase):
    def test_small_contexts_leave_out_the_model_lists(self):
        from ruinedfooocus.features.chat import context_usage

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "generate_image",
                    "parameters": {
                        "properties": {"prompt": {}, "model": {"enum": ["a", "b"]}},
                        "required": ["prompt"],
                    },
                },
            }
        ]
        lean = context_usage.lean_tools(tools, 4096)
        self.assertNotIn("model", lean[0]["function"]["parameters"]["properties"])
        self.assertIn("model", tools[0]["function"]["parameters"]["properties"])
        self.assertIs(context_usage.lean_tools(tools, 32768), tools)


class SeveralImagesTests(unittest.TestCase):
    def test_each_image_prompt_describes_one_image(self):
        from ruinedfooocus.features.chat.image_tool_requests import single_image_prompt

        self.assertEqual(
            single_image_prompt("two photos of a red fox in snow", 2), "a red fox in snow"
        )
        self.assertEqual(single_image_prompt("2 different images: a cat", 2), "a cat")
        # One image, or a count inside the picture, stays as written.
        self.assertEqual(single_image_prompt("two photos of a fox", 1), "two photos of a fox")
        self.assertEqual(single_image_prompt("three cats on a sofa", 3), "three cats on a sofa")
