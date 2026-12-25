"""Drafters and projectors dropped in by hand pair with their chat model."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.features.chat import draft_models


class DrafterTests(unittest.TestCase):
    """Real (tiny) GGUF headers: what llama.cpp and RF read from a drafter."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def gguf(self, name, architecture, **strings):
        keys = {key.replace("__", "."): value for key, value in strings.items()}
        return tiny_gguf(self.root / name, architecture, keys)

    def arguments(self, model, **settings):
        return draft_models.drafter_arguments(model, gpu=True, backend="ROCm", settings=settings)

    def test_a_drafter_named_for_the_model_runs_beside_it(self):
        model = self.gguf("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "muse-glimmer")
        drafter = self.gguf(f"dflash-{model.name}", "dflash")
        arguments = self.arguments(model)
        self.assertEqual(
            arguments[:4], ["--spec-type", "draft-dflash", "--model-draft", str(drafter.resolve())]
        )
        self.assertIn("--spec-draft-ngl", arguments)

    def test_a_drafter_in_another_quant_of_the_same_model_fits(self):
        self.assertEqual(
            draft_models.base_name("Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"), "Qwen4-35B-A3B"
        )
        model = self.gguf("Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", "qwen4exp")
        drafter = self.gguf("dflash-Qwen4-35B-A3B-Q8_0.gguf", "dflash")
        self.gguf("dflash-Qwen4-9B-Q8_0.gguf", "dflash")
        self.assertEqual(draft_models.drafter_for(model), (drafter.resolve(), "draft-dflash"))

    def test_a_file_named_like_a_drafter_but_not_one_is_ignored(self):
        model = self.gguf("Muse-Q4_K.gguf", "muse-glimmer")
        self.gguf(f"dflash-{model.name}", "llama")
        self.assertEqual(self.arguments(model), [])

    def test_a_renamed_file_pairs_by_the_name_and_size_in_its_header(self):
        model = self.gguf(
            "my-favourite.gguf", "qwen4", general__basename="Qwen4", general__size_label="9B"
        )
        drafter = self.gguf("dflash-Qwen4-9B-Q8_0.gguf", "dflash")
        self.assertEqual(draft_models.drafter_for(model), (drafter.resolve(), "draft-dflash"))

    def test_a_fine_tune_without_a_base_model_entry_pairs_by_name_and_size(self):
        # HauhauCS's abliterated Gemma names only basename "gemma-4" and size "26B-A4B".
        tuned = self.gguf(
            "Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf",
            "gemma4",
            general__name="Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced",
            general__basename="gemma-4",
            general__size_label="26B-A4B",
        )
        drafter = self.gguf("gemma4-26b-a4b-it-dflash-Q8_0.gguf", "dflash")
        self.gguf("gemma4-e4b-it-dflash-Q8_0.gguf", "dflash")  # Another size: not it.
        self.assertEqual(draft_models.drafters_for(tuned), [(drafter.resolve(), "draft-dflash")])

    def test_auto_skips_a_separate_drafter_on_a_moe_model(self):
        model = self.gguf("gpt-oss-20b-MXFP4.gguf", "gptoss", gptoss__expert_count=32)
        drafter = self.gguf("gpt-oss-20b-DFlash.gguf", "dflash")
        self.assertEqual(self.arguments(model), [])
        # Picked by hand (or by Find fastest) it still runs.
        chosen = self.arguments(model, llm_drafter_choice={model.name: drafter.name})
        self.assertEqual(chosen[1], "draft-dflash")

    def test_a_saved_depth_is_used(self):
        model = self.gguf("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "muse-glimmer")
        drafter = self.gguf(f"dflash-{model.name}", "dflash")
        arguments = self.arguments(model, llm_drafter_choice={model.name: f"{drafter.name}@5"})
        self.assertEqual(arguments[arguments.index("--spec-draft-n-max") + 1], "5")

    def test_no_drafter_no_arguments(self):
        model = self.gguf("Lonely-Q4_K_M.gguf", "llama")
        self.assertEqual(self.arguments(model), [])

    def test_headers_pair_published_names_and_an_abliterated_fine_tune(self):
        base = self.gguf(
            "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "gemma4", general__name="Gemma-4-26B-A4B-It"
        )
        tuned = self.gguf(
            "Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf",
            "gemma4",
            general__name="Gemma4 26B A4B Uncensored",
            general__base_model__0__name="Gemma 4 26B A4B It",
        )
        dflash = self.gguf(
            "gemma4-26b-a4b-it-dflash-Q8_0.gguf",
            "dflash",
            general__base_model__0__name="Gemma 4 26B A4B It",
        )
        eagle = self.gguf("gemma-4-26B-A4B-it-speculator.eagle3-Q8_0.gguf", "eagle3")
        mtp = self.gguf("mtp-gemma-4-26B-A4B-it-Q8_0.gguf", "gemma4-assistant")
        self.gguf("gemma4-12b-it-dflash-Q8_0.gguf", "dflash")  # Another size: no match.
        for model in (base, tuned):
            found = [path.name for path, _ in draft_models.drafters_for(model)]
            self.assertEqual(found[0], mtp.name)  # Auto: the MTP head first.
            self.assertEqual(set(found), {mtp.name, dflash.name, eagle.name})
        arguments = self.arguments(base)
        self.assertEqual(arguments[:2], ["--spec-type", "draft-mtp"])
        self.assertEqual(arguments[arguments.index("--spec-draft-n-max") + 1], "2")
        self.assertFalse(draft_models.built_in_mtp(mtp))

    def test_the_users_drafter_choice_wins(self):
        model = self.gguf("gpt-oss-20b-MXFP4.gguf", "gpt-oss", general__name="gpt-oss-20b")
        eagle = self.gguf("eagle3-gpt-oss-20b-Q8_0.gguf", "eagle3", general__name="gpt-oss-20b")
        dflash = self.gguf("gpt-oss-20b-DFlash.gguf", "dflash")
        self.assertEqual(draft_models.drafter_for(model)[0], dflash.resolve())  # Preference.
        chosen = {"llm_drafter_choice": {model.name: eagle.name}}
        self.assertIn(str(eagle.resolve()), self.arguments(model, **chosen))
        self.assertEqual(self.arguments(model, llm_drafter_choice={model.name: "None"}), [])

    def test_ngram_self_speculation_adds_to_a_drafter_or_runs_alone(self):
        lone = self.gguf("Lonely-Q4_K_M.gguf", "llama")
        self.assertEqual(
            self.arguments(lone, llm_ngram_speculation="On")[:2], ["--spec-type", "ngram-mod"]
        )
        model = self.gguf("Muse-Q4_K.gguf", "muse-glimmer")
        self.gguf(f"dflash-{model.name}", "dflash")
        arguments = self.arguments(model, llm_ngram_speculation="On")
        self.assertEqual(arguments[:2], ["--spec-type", "draft-dflash,ngram-mod"])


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

    def test_header_readers_skip_a_verified_vocabulary_until_replaced(self):
        from ruinedfooocus.features.models import gguf_metadata as gg

        path = self.folder / "vocabulary.gguf"

        def write(token, width):
            tiny_gguf(path, "qwen4exp", {"tokens": [token] * 5000, "width": width})

        write("a", 16)
        gg.read_scalar_strings(path, ["absent"])
        with patch.object(gg._HeaderStream, "_walk_strings", side_effect=AssertionError):
            self.assertEqual(gg.read_scalar_numbers(path, ["width"]), {"width": 16})
        write("longer", 32)
        self.assertEqual(gg.read_scalar_numbers(path, ["width"]), {"width": 32})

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
        model = tiny_gguf(self.folder / "BigModel-Q4_K_M.gguf", "llama", {})
        tiny_gguf(self.folder / "dflash-BigModel-Q8_0.gguf", "dflash", {"dflash.block_size": 8})

        def depth(backend):
            arguments = draft_models.drafter_arguments(model, gpu=True, backend=backend)
            return arguments[arguments.index("--spec-draft-n-max") + 1]

        self.assertEqual(depth("CUDA 13.5"), "7")  # The publisher's block_size - 1.
        self.assertEqual(depth("ROCm"), "3")  # Measured fastest on AMD.
        self.assertEqual(depth("SYCL"), "3")
        self.assertEqual(draft_models.lookup_table_arguments(model), [])

    def test_settings_set_the_depth_per_vendor_and_can_turn_speculation_off(self):
        model = tiny_gguf(self.folder / "BigModel-Q4_K_M.gguf", "llama", {})
        tiny_gguf(self.folder / "dflash-BigModel-Q8_0.gguf", "dflash", {"dflash.block_size": 16})
        mtp = tiny_gguf(
            self.folder / "Qwenlike-Q4_K_M.gguf", "qwen4exp", {"qwen4exp.nextn_predict_layers": 1}
        )
        custom = {"llm_spec_profiles": {"amd": {"drafter": 5, "mtp": 3}}}

        def depth(path, settings):
            arguments = draft_models.drafter_arguments(
                path, gpu=True, backend="ROCm", settings=settings
            )
            return arguments[arguments.index("--spec-draft-n-max") + 1]

        self.assertEqual(depth(model, custom), "5")
        self.assertEqual(depth(mtp, custom), "3")
        self.assertEqual(depth(model, {}), "3")
        off = {"llm_speculation": "Off"}
        self.assertEqual(draft_models.drafter_arguments(model, gpu=True, settings=off), [])
        self.assertEqual(draft_models.drafter_arguments(mtp, gpu=True, settings=off), [])

    def test_the_vendor_table_is_validated(self):
        from ruinedfooocus.core.settings_schema import validate_known

        ok = validate_known({"llm_spec_profiles": {"nvidia": {"drafter": 0, "mtp": 2}}})
        self.assertEqual(ok["llm_spec_profiles"]["nvidia"]["mtp"], 2)
        for bad in ({"martian": {}}, {"amd": {"drafter": 99}}, {"amd": {"mtp": "x"}}):
            with self.assertRaises(ValueError):
                validate_known({"llm_spec_profiles": bad})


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

    def test_auto_takes_a_projector_only_when_it_is_surely_the_models(self):
        import os

        from ruinedfooocus.features.chat import llama_vision

        self.manager.DOWNLOADABLE_FILES = {}
        for width, expected in ((2048, "mmproj-Qwen4-35B-A3B-F16.gguf"), (4096, None)):
            path = self.projector("mmproj-Qwen4-35B-A3B-F16.gguf", width=width)
            os.utime(path, (width, width))  # Distinct signatures even on a coarse file clock.
            entry = llama_vision.vision_entry(self.manager, str(self.model))
            self.assertEqual(entry.get("mmproj"), expected)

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


class DrafterDepthChoiceTests(unittest.TestCase):
    def test_a_saved_depth_overrides_the_vendor_default(self):
        from ruinedfooocus.features.chat.draft_models import split_choice

        self.assertEqual(split_choice("Built-in@3"), ("Built-in", 3))
        self.assertEqual(split_choice("dflash-x.gguf"), ("dflash-x.gguf", None))
        self.assertEqual(split_choice("Auto"), ("Auto", None))
        self.assertEqual(split_choice("x.gguf@abc"), ("x.gguf", None))
        self.assertEqual(split_choice(None), ("Auto", None))
