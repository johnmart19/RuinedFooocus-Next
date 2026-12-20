"""Drafters and projectors dropped in by hand pair with their chat model."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.features.chat import draft_models


class DrafterTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.model = self.root / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        self.model.write_bytes(b"GGUF")
        draft_models._architecture.cache_clear()

    def test_a_drafter_named_for_the_model_runs_beside_it(self):
        drafter = self.root / f"dflash-{self.model.name}"
        drafter.write_bytes(b"GGUF")
        with patch(
            "ruinedfooocus.features.models.gguf_metadata.read_gguf_header",
            side_effect=lambda path: ({}, "dflash" if path.name.startswith("dflash") else "x"),
        ):
            arguments = draft_models.drafter_arguments(self.model, gpu=True)
        self.assertEqual(
            arguments[:4], ["--model-draft", str(drafter.resolve()), "--spec-type", "draft-dflash"]
        )
        self.assertIn("--spec-draft-ngl", arguments)

    def test_a_drafter_in_another_quant_of_the_same_model_fits(self):
        from ruinedfooocus.features.chat import draft_models

        self.assertEqual(
            draft_models.base_name("Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"), "Qwen4-35B-A3B"
        )
        self.assertEqual(draft_models.base_name("Qwen4-35B-A3B-Q8_0.gguf"), "Qwen4-35B-A3B")
        folder = Path(tempfile.mkdtemp())
        model = folder / "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
        drafter = folder / "dflash-Qwen4-35B-A3B-Q8_0.gguf"
        other = folder / "dflash-Qwen4-9B-Q8_0.gguf"
        for path in (model, drafter, other):
            path.write_bytes(b"GGUF")
        with patch.object(
            draft_models,
            "drafter_architecture",
            side_effect=lambda path: "dflash" if Path(path).is_file() else None,
        ):
            found = draft_models.drafter_for(model)
        self.assertEqual(found, (drafter.resolve(), "draft-dflash"))

    def test_a_file_named_like_a_drafter_but_not_one_is_ignored(self):
        (self.root / f"dflash-{self.model.name}").write_bytes(b"GGUF")
        with patch(
            "ruinedfooocus.features.models.gguf_metadata.read_gguf_header",
            return_value=({}, "llama"),
        ):
            self.assertEqual(draft_models.drafter_arguments(self.model, gpu=True), [])

    def test_no_drafter_no_arguments(self):
        self.assertEqual(draft_models.drafter_arguments(self.model, gpu=False), [])


class ProjectorPairingTests(unittest.TestCase):
    def test_the_longest_matching_projector_is_chosen(self):
        from ruinedfooocus.features.chat.llama_vision import local_projector

        root = Path(tempfile.mkdtemp())
        for name in (
            "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
            "mmproj-Muse.gguf",
            "mmproj-Other.gguf",
        ):
            (root / name).write_bytes(b"GGUF")
        manager = SimpleNamespace(get_model_folders=lambda folder: [str(root)])
        self.assertEqual(
            local_projector(manager, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
            "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        )
        self.assertIsNone(local_projector(manager, "Qwen3-8B-Q4_K_M.gguf"))


class AutodetectChatFilesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def category(self, name, architecture, general_type):
        from ruinedfooocus.features.models import model_inbox

        path = self.root / name
        path.write_bytes(b"GGUF")
        with (
            patch(
                "ruinedfooocus.features.models.gguf_metadata.read_gguf_header",
                return_value=({"a": {}}, architecture),
            ),
            patch(
                "ruinedfooocus.features.models.gguf_metadata.read_scalar_strings",
                return_value={"general.type": general_type},
            ),
        ):
            return model_inbox._local_category(path)

    def test_projector_and_drafter_gguf_go_to_chat_folders(self):
        self.assertEqual(self.category("mmproj-x.gguf", "clip", "mmproj"), "vision")
        self.assertEqual(self.category("dflash-x.gguf", "dflash", "model"), "llm")

    def test_a_transformers_drafter_stays_and_says_what_to_use(self):
        import torch
        from safetensors.torch import save_file

        from ruinedfooocus.features.models import model_inbox

        path = self.root / "model.safetensors"
        save_file(
            {
                "candidate_selector.successor_codebook": torch.zeros(2, 2),
                "fc.weight": torch.zeros(2, 2),
                "layers.4.self_attn.q_proj.weight": torch.zeros(2, 2),
            },
            str(path),
        )
        self.assertIsNone(model_inbox._local_category(path))
        self.assertIn("dflash-*.gguf", model_inbox.unknown_reason(path))


def tiny_gguf(path, architecture, numbers):
    """A real GGUF with only metadata: what RF reads before loading a model."""
    import numpy as np
    from gguf import GGUFWriter

    writer = GGUFWriter(str(path), architecture)
    for key, value in numbers.items():
        if isinstance(value, list):
            writer.add_array(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        else:
            writer.add_uint32(key, value)
    writer.add_tensor("token_embd.weight", np.zeros((2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


class SpeculativeDecodingTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def test_header_numbers_are_read_without_loading_the_model(self):
        from ruinedfooocus.features.models.gguf_metadata import read_scalar_numbers

        path = tiny_gguf(
            self.folder / "m.gguf",
            "qwen4exp",
            {"qwen4exp.nextn_predict_layers": 1, "qwen4exp.ple.layers": [1, 2]},
        )
        self.assertEqual(
            read_scalar_numbers(path, ["qwen4exp.nextn_predict_layers", "qwen4exp.ple.layers"]),
            {"qwen4exp.nextn_predict_layers": 1, "qwen4exp.ple.layers": 1},
        )

    def test_a_model_with_its_own_mtp_head_uses_it_and_keeps_its_table_in_ram(self):
        model = tiny_gguf(
            self.folder / "Qwen4-35B-A3B-Q3_K_XL.gguf",
            "qwen4exp",
            {"qwen4exp.nextn_predict_layers": 1, "qwen4exp.ple.layers": [1]},
        )
        tiny_gguf(
            self.folder / "dflash-Qwen4-35B-A3B-Q8_0.gguf", "dflash", {"dflash.block_size": 8}
        )
        self.assertEqual(
            draft_models.drafter_arguments(model, gpu=True),
            ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"],
        )
        self.assertEqual(
            draft_models.lookup_table_arguments(model), ["-ot", "per_layer_token_embd=CPU"]
        )

    def test_a_drafter_is_asked_for_at_most_its_block_size_minus_one(self):
        model = tiny_gguf(self.folder / "Big-Q4_K_M.gguf", "llama", {})
        tiny_gguf(self.folder / "dflash-Big-Q8_0.gguf", "dflash", {"dflash.block_size": 8})

        def depth(backend):
            arguments = draft_models.drafter_arguments(model, gpu=True, backend=backend)
            return arguments[arguments.index("--spec-draft-n-max") + 1]

        self.assertEqual(depth("CUDA 13.5"), "7")  # The publisher's block_size - 1.
        self.assertEqual(depth("Vulkan"), "3")  # Measured fastest off CUDA.
        self.assertEqual(depth("ROCm"), "3")
        self.assertEqual(draft_models.lookup_table_arguments(model), [])


class GenericProjectorTests(unittest.TestCase):
    def setUp(self):
        self.models = Path(tempfile.mkdtemp())
        self.vision = Path(tempfile.mkdtemp())
        self.manager = SimpleNamespace(get_model_folders=lambda kind: [str(self.vision)])
        self.model = tiny_gguf(
            self.models / "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
            "qwen4exp",
            {"general.name": "Qwen4-35B-A3B", "qwen4exp.embedding_length": 2048},
        )

    def projector(self, name, model_name="Qwen4-35B-A3B", width=2048):
        return tiny_gguf(
            self.vision / name,
            "clip",
            {"general.name": model_name, "clip.vision.projection_dim": width},
        )

    def test_a_generic_projector_gets_its_model_name_on_import(self):
        from ruinedfooocus.features.chat.llama_vision import projector_import_name

        path = self.projector("mmproj-F16.gguf")
        self.assertEqual(projector_import_name(path), "mmproj-Qwen4-35B-A3B-F16.gguf")
        named = self.projector("mmproj-Qwen4-35B-A3B-BF16.gguf")
        self.assertIsNone(projector_import_name(named))

    def test_a_projector_named_in_another_precision_pairs(self):
        from ruinedfooocus.features.chat.llama_vision import local_projector

        self.projector("mmproj-Qwen4-35B-A3B-F16.gguf")
        self.assertEqual(
            local_projector(self.manager, self.model.name), "mmproj-Qwen4-35B-A3B-F16.gguf"
        )

    def test_a_generic_projector_pairs_by_its_header(self):
        from ruinedfooocus.features.chat.llama_vision import local_projector

        self.projector("mmproj-BF16.gguf", model_name="Other-Model")
        self.projector("mmproj-F16.gguf")
        self.assertIsNone(local_projector(self.manager, self.model.name))
        self.assertEqual(
            local_projector(self.manager, self.model.name, self.model), "mmproj-F16.gguf"
        )

    def test_a_generic_projector_of_another_width_does_not_pair(self):
        from ruinedfooocus.features.chat.llama_vision import local_projector

        self.projector("mmproj-F16.gguf", width=4096)
        self.assertIsNone(local_projector(self.manager, self.model.name, self.model))


class LookupTableVramTests(unittest.TestCase):
    def test_the_vram_hint_leaves_out_a_part_that_stays_in_ram(self):
        from ruinedfooocus.features.chat.llama_models import _vram_hint

        folder = Path(tempfile.mkdtemp())
        first = tiny_gguf(
            folder / "Big-Q3-00001-of-00002.gguf", "qwen4exp", {"qwen4exp.ple.layers": [1]}
        )
        (folder / "Big-Q3-00002-of-00002.gguf").write_bytes(b"\0" * 64 * 1024**2)
        # Only the tiny first part counts: below the 1 MiB floor, no hint at all.
        self.assertEqual(_vram_hint(first.name, str(first), True), "")
        plain = tiny_gguf(folder / "Other-Q3-00001-of-00002.gguf", "llama", {})
        (folder / "Other-Q3-00002-of-00002.gguf").write_bytes(b"\0" * 64 * 1024**2)
        self.assertEqual(_vram_hint(plain.name, str(plain), True), "~0.6 GiB VRAM")


class ProjectorKeptTests(unittest.TestCase):
    def pipeline(self, loaded_with_projector):
        import sys
        from contextlib import ExitStack
        from types import ModuleType

        from tests.test_comfy_template_route import stand_in_module

        # The pipeline module imports the worker and ComfyUI (not in CPU tests); a
        # copy imported against stand-ins is not left behind for other tests.
        name = "ruinedfooocus.features.chat.llama_pipeline"
        imported_here = name not in sys.modules
        if imported_here:
            self.addCleanup(sys.modules.pop, name, None)
        with ExitStack() as stack:
            if imported_here:
                comfy = ModuleType("comfy")
                comfy.model_management = ModuleType("comfy.model_management")
                for name, module in (
                    ("ruinedfooocus.app.async_worker", ModuleType("async_worker")),
                    ("comfy", comfy),
                    ("comfy.model_management", comfy.model_management),
                ):
                    stack.enter_context(stand_in_module(name, module))
            from ruinedfooocus.features.chat import llama_pipeline

        cls = next(
            value
            for value in vars(llama_pipeline).values()
            if isinstance(value, type) and hasattr(value, "turn_vision")
        )
        pipeline = cls.__new__(cls)
        pipeline.llm = object()
        pipeline.vision_projector = "mmproj.gguf" if loaded_with_projector else None
        pipeline.current_model_settings = lambda model, vision, values=None: (model, vision)
        pipeline.model_settings = ("m.gguf", loaded_with_projector)
        return pipeline

    def test_a_text_turn_keeps_a_loaded_projector(self):
        self.assertTrue(self.pipeline(True).turn_vision("m.gguf", False))

    def test_a_text_turn_loads_none_when_none_is_loaded(self):
        self.assertFalse(self.pipeline(False).turn_vision("m.gguf", False))

    def test_another_model_does_not_inherit_the_projector(self):
        self.assertFalse(self.pipeline(True).turn_vision("other.gguf", False))


class ThinkingSwitchTests(unittest.TestCase):
    def test_a_template_refusing_both_switches_is_retried_with_one(self):
        from ruinedfooocus.backends.llama.llama_server import Server

        sent = []

        class Response:
            def __init__(self, ok):
                self.ok, self.status_code = ok, 200 if ok else 500
                self.text = "" if ok else "Conflicting thinking settings: enable_thinking=false"

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def close(self):
                pass

            def json(self):
                return {"choices": []}

        def post(url, json, stream, timeout):
            sent.append(json["chat_template_kwargs"])
            return Response(ok="reasoning_effort" not in json["chat_template_kwargs"])

        server = Server.__new__(Server)
        server.url = "http://x"
        server.session = SimpleNamespace(post=post)
        kwargs = {"enable_thinking": False, "reasoning_effort": "low"}
        server._request("/v1/chat/completions", {"chat_template_kwargs": kwargs})
        self.assertEqual(sent, [kwargs, {"enable_thinking": False}])


class LoadFailureTests(unittest.TestCase):
    def test_an_unknown_projector_type_says_what_to_do(self):
        from ruinedfooocus.backends.llama.llama_server import exit_reason

        log = Path(tempfile.mkdtemp()) / "server.log"
        log.write_text(
            '{"msg":"mtmd_init_from_file: error: load_hparams: unknown projector type: '
            'muse-glimmer-1.5\\n"}\n',
            encoding="utf-8",
        )
        reason = exit_reason(log)
        self.assertIn("muse-glimmer-1.5", reason)
        self.assertIn("No vision projector", reason)
        log.write_text("something else\n", encoding="utf-8")
        self.assertIsNone(exit_reason(log))


if __name__ == "__main__":
    unittest.main()
