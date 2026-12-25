"""Document search in Chat: which model, what it is asked with, and vectors that never mix."""

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.llama import embedding_server
from ruinedfooocus.core.settings_schema import (
    LLAMA_EMBEDDING_MODELS,
    TXTAI_EMBEDDING_MODELS,
    validate_known,
)
from ruinedfooocus.features.chat import (
    attachment_retrieval,
    embedding_index,
    embedding_models,
    rag_preparation,
)


def gguf(path, architecture, **numbers):
    """A GGUF header without tensors."""

    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()

    fields = [text("general.architecture") + struct.pack("<I", 8) + text(architecture)]
    fields += [
        text(f"{architecture}.{key}") + struct.pack("<II", 4, value)
        for key, value in numbers.items()
    ]
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields))
    Path(path).write_bytes(head + b"".join(fields))
    return Path(path)


class ModelTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for patcher in (
            patch.object(embedding_models, "folders", lambda: [self.folder]),
            patch.object(rag_preparation, "txtai_installed", lambda _: self.legacy),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.legacy = False

    def install(self, number):
        model = embedding_models.offered()[number]
        with (self.folder / model.file).open("wb") as file:
            file.truncate(model.size)
        return model.id

    def test_each_offered_model_is_pinned_with_its_licence(self):
        for model in embedding_models.offered():
            with self.subTest(model.id):
                self.assertRegex(model.url, r"/resolve/[0-9a-f]{40}/[^/]+\.gguf$")
                self.assertRegex(model.sha256, r"^[0-9a-f]{64}$")
                self.assertIn(model.licence, ("Apache-2.0", "MIT"))
                self.assertIn(model.pooling, ("mean", "cls", "last"))
                self.assertTrue(model.dimensions and model.note and model.size)
                self.assertEqual(
                    embedding_models.prefixes(model.file),
                    (model.query_prefix, model.document_prefix),
                )

    def test_auto_takes_what_is_here_and_else_the_small_default(self):
        self.assertEqual(embedding_models.resolve("Auto"), LLAMA_EMBEDDING_MODELS[0])
        self.legacy = True  # An old English-only model is no reason to stay with it...
        self.assertEqual(embedding_models.resolve(None), LLAMA_EMBEDDING_MODELS[0])
        # ...but offline it is better than no answer.
        self.assertEqual(embedding_models.resolve(None, offline=True), TXTAI_EMBEDDING_MODELS[-1])
        installed = self.install(3)
        self.assertEqual(embedding_models.resolve("Auto"), installed)
        self.assertEqual(embedding_models.resolve("Auto", offline=True), installed)
        # A saved choice stays the choice.
        for chosen in (TXTAI_EMBEDDING_MODELS[0], LLAMA_EMBEDDING_MODELS[4]):
            self.assertEqual(embedding_models.resolve(chosen), chosen)

    def test_half_a_file_is_not_installed(self):
        model = embedding_models.offered()[0]
        (self.folder / model.file).write_bytes(b"GGUF")
        self.assertFalse(embedding_models.choices()[0]["installed"])

    def test_a_file_of_the_users_is_known_by_its_header(self):
        cases = (
            ("my-e5.gguf", "bert", {"pooling_type": 1}, True),
            ("Qwen3-Embedding-8B.gguf", "qwen3", {"pooling_type": 3}, True),
            ("encoder.gguf", "modern-bert", {}, True),
            ("reranker.gguf", "bert", {"pooling_type": 4}, False),
            ("chat.gguf", "qwen3", {"context_length": 4096}, False),
        )
        for name, architecture, numbers, expected in cases:
            with self.subTest(name):
                path = gguf(self.folder / name, architecture, **numbers)
                self.assertEqual(embedding_models.is_embedding_file(path), expected)
        found = {model.file: model for model in embedding_models.own_files()}
        self.assertEqual(len(found), 3)
        self.assertEqual(found["Qwen3-Embedding-8B.gguf"].pooling, "last")
        self.assertTrue(found["Qwen3-Embedding-8B.gguf"].query_prefix.startswith("Instruct"))
        mine = found["my-e5.gguf"].id
        self.assertEqual(validate_known({"rag_embedding_model": mine})["rag_embedding_model"], mine)
        self.assertEqual(embedding_models.resolve(mine), mine)
        Path(mine.removeprefix("file:")).unlink()
        self.assertEqual(embedding_models.resolve(mine), LLAMA_EMBEDDING_MODELS[0])

    def test_names_without_a_model_are_refused(self):
        for wrong in ("sentence-transformers/other", "file:C:/notes.txt", None, 3):
            with self.subTest(wrong), self.assertRaises(ValueError):
                validate_known({"rag_embedding_model": wrong})

    def test_a_chat_request_captures_the_pinned_file_and_chats_build(self):
        arguments = SimpleNamespace(offline=True)
        values = {"rag_embedding_model": LLAMA_EMBEDDING_MODELS[1], "llama_backend": "CUDA"}
        prepared = rag_preparation.capture_chat_rag([1], values, launch_args=arguments)
        self.assertEqual(prepared.artifacts[0].sha256, embedding_models.offered()[1].sha256)
        self.assertEqual(prepared.settings["runtime"]["llama_backend"], "CUDA")
        self.assertFalse(prepared.settings["runtime"]["cpu_only_build"])
        with self.assertRaisesRegex(ValueError, "Online mode"):
            rag_preparation.prepare_rag(prepared)


def prepared(model="a", dimensions=2, min_score=0.5):
    encoder = {
        "engine": "llama.cpp",
        "model_id": model,
        "pooling": "mean",
        "max_length": 512,
        "dimensions": dimensions,
        "query_prefix": "Q: ",
        "document_prefix": "D: ",
        "min_score": min_score,
    }
    return SimpleNamespace(
        settings={"encoder": encoder, "gpu": True, "runtime": {}},
        model=Path("m.gguf"),
        artifacts=(),
    )


class DamagedModelTests(unittest.TestCase):
    """A power cut left zeros in the search model."""

    def setUp(self):
        from ruinedfooocus.core.preparation import PreparationRequest
        from ruinedfooocus.features.chat.model_preparation import ModelPreparation

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.whole = b"search model" * 100
        self.path = self.root / "rag" / "model.gguf"
        self.path.parent.mkdir()
        self.path.write_bytes(bytes(len(self.whole)))
        request = PreparationRequest(
            "https://huggingface.co/a/b/resolve/main/model.gguf",
            self.path,
            len(self.whole),
            hashlib.sha256(self.whole).hexdigest(),
        )
        self.prepared = lambda offline: ModelPreparation(
            self.path, (request,), json.dumps({"offline": offline, "gpu": False})
        )
        self.fetched = 0

    def prepare(self, offline=False, own="rag"):
        from ruinedfooocus.core.preparation import PreparationService
        from ruinedfooocus.features.chat import rag_preparation

        def transport(_request, staging, _progress, _cancelled):
            self.fetched += 1
            (staging / "whole").write_bytes(self.whole)
            return staging / "whole"

        service = PreparationService(transport=transport, staging_root=self.root / "staging")
        self.addCleanup(service.close)
        with (
            patch("ruinedfooocus.core.path.rag_root", return_value=self.root / own),
            patch.object(rag_preparation, "data_path", side_effect=self.root.joinpath),
        ):
            return rag_preparation.prepare_rag(self.prepared(offline), service=service)

    def test_it_is_fetched_again_once(self):
        self.prepare()
        self.assertEqual(self.path.read_bytes(), self.whole)
        self.prepare()
        self.assertEqual(self.fetched, 1)

    def test_offline_says_what_to_do_and_keeps_it(self):
        with self.assertRaisesRegex(ValueError, "damaged. Go online"):
            self.prepare(offline=True)
        self.assertTrue(self.path.is_file())

    def test_a_file_in_another_folder_is_never_deleted(self):
        with self.assertRaisesRegex(ValueError, "Delete this file"):
            self.prepare(own="elsewhere")
        self.assertTrue(self.path.is_file())


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.asked = []
        for patcher in (
            patch.object(embedding_server, "embed", self.embed),
            patch.object(attachment_retrieval, "index_identity", lambda *_: "same"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        embedding_index.forget()
        self.addCleanup(embedding_index.forget)

    def embed(self, model, texts, settings, **options):
        self.asked.append((texts, options))
        return [[1.0, 0.0] if "cat" in text else [0.0, 1.0] for text in texts]

    def test_question_and_passages_get_their_own_prefix(self):
        index = embedding_index.LlamaIndex(prepared(), content=True)
        index.index(["a cat", "a dog"])
        self.assertEqual(index.search("which cat?", limit=1)[0]["text"], "a cat")
        self.assertEqual(self.asked[0][0], ["D: a cat", "D: a dog"])
        self.assertEqual(self.asked[1][0], ["Q: which cat?"])
        self.assertEqual(self.asked[0][1]["max_tokens"], 512)

    def test_a_document_is_read_once_per_model(self):
        for model, reads in (("a", 1), ("a", 0), ("b", 1), ("a", 0)):
            self.asked.clear()
            embedding_index.LlamaIndex(prepared(model)).index([(7, "a cat"), (8, "a cat")])
            self.assertEqual(len(self.asked), reads, model)
        self.assertEqual(len(embedding_index._vectors), 2)

    def test_vectors_of_another_size_are_refused(self):
        with self.assertRaisesRegex(RuntimeError, "Choose another model"):
            embedding_index.LlamaIndex(prepared(dimensions=768)).index(["a cat"])

    def test_a_slow_pc_stops_in_time_and_reads_on_at_the_next_question(self):
        texts = [f"text {number}" for number in range(100)]
        for expected in (64, 100):
            index = embedding_index.LlamaIndex(prepared())
            share = index.index(texts, seconds=0)
            self.assertEqual((len(index.keys), share), (expected, expected / 100))

    def test_a_question_in_another_language_reaches_the_whole_document(self):
        words = [f"Line {n} about dogs and their food.".ljust(300, ".") for n in range(300)]
        words[222] = "The cat sleeps on the roof."
        file = SimpleNamespace(source="D1", name="a.txt", text="\n".join(words), pages=())
        turn = SimpleNamespace(files=[file])
        found = attachment_retrieval.prepare_passages(turn, "Где спит кошка?", lambda: None)
        self.assertGreaterEqual(len(found), 290)
        # The first ones to read come from all over it.
        self.assertGreater(max(p.start for p in found[:8]) - min(p.start for p in found[:8]), 200)
        item = SimpleNamespace(cancelled=threading.Event())
        with patch.object(attachment_retrieval, "_READ_SECONDS", 60):
            ranked = attachment_retrieval.rank_passages(
                found, "cat, где ты спишь?", prepared(), item, lambda: None
            )
        self.assertIn("cat", ranked[0].text)
        self.assertEqual(len(ranked), 1)  # The others are below the model's own limit.

    def test_the_rarest_word_of_the_question_comes_first(self):
        lines = ["the food of the dog".ljust(300, ".")] * 20 + ["valve".ljust(300, ".")]
        file = SimpleNamespace(source="D1", name="a.txt", text="\n".join(lines), pages=())
        found = attachment_retrieval.prepare_passages(
            SimpleNamespace(files=[file]), "the valve of the dog", lambda: None
        )
        self.assertIn("valve", found[0].text)


class ServerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = Path(folder.name) / "m.gguf"
        self.model.write_bytes(b"x")
        self.started = []
        self.addCleanup(embedding_server.stop)
        test = self

        class Server:
            def __init__(self, model, settings, *, gpu, **options):
                self.gpu, self.closed = gpu, False
                self.process = SimpleNamespace(poll=lambda: 0 if self.closed else None)
                test.started.append(self)

            def embed(self, texts, check=None):
                if self.gpu and test.card_fails:
                    raise RuntimeError("out of memory")
                return [[1.0]] * len(texts)

            def close(self):
                self.closed = True

        self.card_fails, self.room = False, True
        for patcher in (
            patch.object(embedding_server, "EmbeddingServer", Server),
            patch.object(embedding_server, "card_has_room", lambda *_: self.room),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_it(self, count=100, gpu=True):
        return embedding_server.embed(self.model, ["x"] * count, {}, gpu=gpu)

    def test_the_card_is_free_again_at_once_and_the_processor_later(self):
        self.run_it()
        self.assertTrue(self.started[0].gpu and self.started[0].closed)
        self.run_it(count=1)
        self.run_it(count=1)
        self.assertEqual(len(self.started), 2)
        self.assertFalse(self.started[1].gpu or self.started[1].closed)
        self.assertTrue(embedding_server._state["timer"].daemon)
        embedding_server._stop_idle(embedding_server._state["timer"])
        self.assertTrue(self.started[1].closed)

    def test_one_start_serves_a_whole_request(self):
        with embedding_server.held():
            self.run_it()
            self.run_it()
            self.assertFalse(self.started[0].closed)
        self.assertEqual([server.closed for server in self.started], [True])

    def test_without_room_or_after_a_fault_the_processor_does_it(self):
        self.room = False
        self.run_it()
        self.assertEqual([server.gpu for server in self.started], [False])
        embedding_server.stop()
        self.started.clear()
        self.room, self.card_fails = True, True
        self.assertEqual(len(self.run_it()), 100)
        self.assertEqual([server.gpu for server in self.started], [True, False])
        self.assertTrue(self.started[0].closed)

    def test_the_card_needs_room_beside_what_is_loaded(self):
        from ruinedfooocus.app import game_watch, resource_monitor

        gib = 1024**3
        with patch.object(game_watch, "running", lambda: None):
            for free, expected in ((None, False), (1 * gib, False), (4 * gib, True)):
                vram = {"vram": {"free": free, "total": 8 * gib}}
                with patch.object(resource_monitor, "sample", lambda vram=vram: vram):
                    # The real check, not the stand-in of this class.
                    self.assertEqual(REAL_ROOM(self.model, {"llm_vram_margin_mb": 768}), expected)
        with patch.object(game_watch, "running", lambda: "game.exe"):
            self.assertFalse(REAL_ROOM(self.model, {}))

    def test_the_processor_start_touches_no_card(self):
        for gpu in (True, False):
            command = embedding_server.server_command(
                "llama-server", self.model, gpu=gpu, port=1, token="t", pooling="cls"
            )
            self.assertIn("--embedding", command)
            self.assertEqual(command[command.index("--pooling") + 1], "cls")
            self.assertEqual("--device" in command, not gpu)


REAL_ROOM = embedding_server.card_has_room


class CatalogueTests(unittest.TestCase):
    def test_the_manifest_matches_the_settings(self):
        from ruinedfooocus.core.model_catalogue import manifests_directory

        data = json.loads(
            (manifests_directory() / "rag_embedding_models.json").read_text(encoding="utf-8")
        )
        self.assertEqual(tuple(row["id"] for row in data["llama_models"]), LLAMA_EMBEDDING_MODELS)


if __name__ == "__main__":
    unittest.main()
