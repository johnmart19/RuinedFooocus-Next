"""Discover: chat and vision models with their capabilities, quantizations and fit."""

import unittest

from ruinedfooocus.features.chat import model_discovery as md

GB = 1024**3


def _item(name, template="", files=(), pipeline=None):
    return {
        "id": f"owner/{name}",
        "tags": ["gguf", "license:apache-2.0"],
        "gguf": {"total": 8e9, "architecture": "qwen3", "chat_template": template},
        "siblings": [{"rfilename": f} for f in files],
        "pipeline_tag": pipeline,
    }


class CapabilityTests(unittest.TestCase):
    def test_tools_and_reasoning_come_from_the_template(self):
        caps = md.template_capabilities("{% if tools %}...tool_calls...<think>{% endif %}")
        self.assertEqual(caps, {"tools": True, "reasoning": True})
        self.assertEqual(md.template_capabilities(""), {"tools": False, "reasoning": False})

    def test_vision_needs_a_projector_and_vision_models_are_kept_apart(self):
        chat = md._entry(_item("Gemma-4-12B-it-GGUF", "tools tool_calls", ["mmproj-F16.gguf"]))
        self.assertTrue(chat["vision"])
        self.assertEqual(chat["kind"], "chat")  # A chat model that can also see.
        reader = md._entry(_item("Qwen3-VL-8B-Instruct-GGUF", "", ["mmproj-F16.gguf"]))
        self.assertEqual(reader["kind"], "vision")
        text = md._entry(_item("gemma-3-1b-it-GGUF", "image here", ["model-Q4_K_M.gguf"]))
        self.assertFalse(text["vision"])  # The template alone does not mean it can see.


class SearchTests(unittest.TestCase):
    def test_parts_that_only_speed_up_another_model_are_not_offered(self):
        items = [_item(name) for name in ("Qwen4-GGUF", "Qwen4-DFlash2-GGUF", "LFM3-DSpark-GGUF")]
        items.append(_item("Gemma-helper-GGUF"))
        items[-1]["gguf"]["architecture"] = "eagle3"
        original = md._cached
        md._cached = lambda cache_dir, key, fetch: items
        try:
            found = md.search("trending", "unused")
        finally:
            md._cached = original
        self.assertEqual([entry["name"] for entry in found], ["Qwen4-GGUF"])


class QuantizationTests(unittest.TestCase):
    def test_split_files_group_and_projectors_stay_apart(self):
        manifest = {
            "sha": "abc",
            "siblings": [
                {"rfilename": "m-Q4_K_M.gguf", "size": 5 * GB},
                {"rfilename": "m-Q8_0-00001-of-00002.gguf", "size": 5 * GB},
                {"rfilename": "m-Q8_0-00002-of-00002.gguf", "size": 4 * GB},
                {"rfilename": "mmproj-m-F16.gguf", "size": GB // 2},
            ],
        }
        original = md._cached
        md._cached = lambda cache_dir, key, fetch: manifest
        try:
            files = md.repository_files("owner/m-GGUF", "unused")
        finally:
            md._cached = original
        quants = {row["quant"]: row for row in files["quantizations"]}
        self.assertEqual(set(quants), {"Q4_K_M", "Q8_0"})
        self.assertEqual(len(quants["Q8_0"]["files"]), 2)
        self.assertEqual(quants["Q8_0"]["bytes"], 9 * GB)
        self.assertEqual([p["name"] for p in files["projectors"]], ["mmproj-m-F16.gguf"])

    def test_fit_and_recommendation(self):
        files = {
            "projectors": [],
            "quantizations": [
                {"quant": "Q4_K_M", "bytes": 5 * GB},
                {"quant": "Q8_0", "bytes": 9 * GB},
                {"quant": "F16", "bytes": 30 * GB},
            ],
        }
        md.with_fit(files, 12 * GB, 48 * GB)
        rows = {row["quant"]: row for row in files["quantizations"]}
        self.assertEqual(rows["Q8_0"]["fit"], "full_gpu")
        self.assertTrue(rows["Q8_0"]["recommended"])  # Best quality that fits the GPU.
        self.assertEqual(rows["F16"]["fit"], "partial_gpu")
        self.assertEqual(md.fit(100 * GB, 12 * GB, 32 * GB), "too_large")
        self.assertEqual(md.fit(10 * GB, None, 32 * GB), "cpu")


if __name__ == "__main__":
    unittest.main()
