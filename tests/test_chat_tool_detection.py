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
