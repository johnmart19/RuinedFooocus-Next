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
