"""A chat model without its picture reader: no way of asking it downloads one by itself, and
what another model reads for it arrives in its message."""

from base64 import b64encode
import json
from pathlib import Path
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

import ruinedfooocus.app.state as shared
from ruinedfooocus.app import api_runtime
from ruinedfooocus.core.preparation import PreparationRequest
from ruinedfooocus.features.chat import (
    borrowed_eyes,  # noqa: F401
    llama_models,
    model_discovery,
    model_preparation,
)
from ruinedfooocus.backends.llama import llama_server  # noqa: F401
from ruinedfooocus.server.routes import chat, models as model_routes, system  # noqa: F401
from ruinedfooocus.server.schemas import ChatCompletionRequest, ChatLoadRequest
from tests.test_chat_documents import pdf

# Loaded above, not in a test: each test puts sys.modules back, and a module loaded meanwhile
# would exist twice afterwards.
OWNER = ("ui", "local", "default")


class Catalogue:
    """Two chat models with a picture reader in the catalogue; "eyes" has it on this PC."""

    def __init__(self, root):
        self.root = root
        self.model_paths = {"temp_outputs_path": str(root), "cache_path": str(root)}
        self.DOWNLOADABLE_FILES = {}
        for name in ("blind", "eyes"):
            (root / f"{name}.gguf").write_bytes(b"GGUF")
            for key, extra in (
                (f"llm/{name}.gguf", {"mmproj": f"mmproj-{name}.gguf"}),
                (f"vision/mmproj-{name}.gguf", {}),
            ):
                kind, filename = key.split("/")
                self.DOWNLOADABLE_FILES[key] = dict(
                    extra,
                    path=f"path_{kind}",
                    filename=filename,
                    url=f"https://host/{filename}",
                    sha256="a" * 64,
                    size=1234,
                )
        (root / "mmproj-eyes.gguf").write_bytes(b"GGUF")

    def get_model_folders(self, _kind):
        return [self.root]

    def get_folder_file_path(self, _folder, filename, default=None, progress=None):
        candidate = self.root / filename
        return str(candidate) if candidate.is_file() else default

    def preparation_request(self, key, destination=None):
        name = self.DOWNLOADABLE_FILES[key]["filename"]
        return PreparationRequest(f"https://host/{name}", Path(destination or self.root / name))


class PathCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.manager = Catalogue(self.root)
        self.blind, self.eyes = (str(self.root / f"{n}.gguf") for n in ("blind", "eyes"))
        self.picture = self.root / "fox.png"
        Image.new("RGB", (8, 8)).save(self.picture)
        self.queued = []
        self.worker = SimpleNamespace(
            register_event_listener=lambda listener: None, add_task=self.add_task
        )
        self.models = {"blind.gguf": self.blind}
        for item in (
            patch.object(shared, "path_manager", self.manager, create=True),
            patch.dict(shared.settings.default_settings, {"llama_mmproj": "Auto"}),
            patch.object(shared.settings, "save_settings"),
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": self.worker}),
            patch("ruinedfooocus.app.async_worker", self.worker, create=True),
            patch.object(llama_models, "local_models", side_effect=lambda: self.models),
            patch.object(chat, "_ensure_chat_ws_listener"),
            patch.object(chat, "current_request_owner", return_value=OWNER),
            patch.object(chat, "_resolve_allowed_file", side_effect=Path),
            patch.object(chat, "_create_image_settings", return_value={}),
            patch.object(chat, "_media_picture", return_value=None),
            patch.object(chat, "_caption_image_fallback", return_value="A red fox."),
            patch(
                "ruinedfooocus.server.routes.generation._load_pil",
                return_value=Image.new("RGB", (8, 8)),
            ),
            patch.object(
                api_runtime,
                "configured_chat_model",
                return_value=("chat/blind.gguf", {"path": self.blind}),
            ),
        ):
            item.start()
            self.addCleanup(item.stop)

    def add_task(self, data):
        """As the worker takes a Chat job over: with every file it will fetch."""
        self.queued.append(
            model_preparation.capture_chat_request(
                data, shared.settings.default_settings, self.manager, self.models
            )
        )
        return 7

    def missing(self):
        """The files the queued job would download."""
        found = model_preparation.chat_artifacts(self.queued[-1])
        return [item.destination.name for item in found if not item.destination.is_file()]


class NoSilentDownloadTests(PathCase):
    def load(self, model, **options):
        chat.load_chat_model(ChatLoadRequest(model=model, projector="Auto", **options), None)

    def test_loading_fetches_the_reader_only_when_asked(self):
        self.load(self.blind, own_reader=False)
        self.assertEqual(self.missing(), [])
        self.assertFalse(self.queued[-1]["_chat_preparation"].vision)
        self.load(self.blind, own_reader=True)
        self.assertEqual(self.missing(), ["mmproj-blind.gguf"])

    def test_loading_uses_a_reader_that_is_here(self):
        self.load(self.eyes, own_reader=False)
        self.assertEqual(
            self.queued[-1]["_chat_preparation"].projector, self.root / "mmproj-eyes.gguf"
        )

    def test_a_load_reads_the_picture_reader_chosen_with_it(self):
        defaults = shared.settings.default_settings
        with patch.dict(defaults, {"llama_mmproj": "older.gguf", "llama_localfile": "older"}):
            self.load(self.eyes)
            self.assertEqual(self.queued[-1]["_chat_preparation"].settings["llama_mmproj"], "Auto")
            # A model that cannot be queued does not become the chosen one.
            defaults["llama_localfile"] = "older"
            with patch.object(chat, "_add_chat_task", side_effect=ValueError("No such model")):
                with self.assertRaises(chat.HTTPException):
                    self.load("missing.gguf")
            self.assertEqual(defaults["llama_localfile"], "older")

    def ask(self, **options):
        """A message with a picture, on the way that also offers tools."""
        chat._start_chat(
            ChatCompletionRequest(
                messages=[{"role": "user", "content": "What is it?"}],
                images=[str(self.picture)],
                media_tools=["audio"],
                own_reader=False,
                stream=True,
                **options,
            ),
            OWNER,
            None,
        )
        return self.queued[-1]

    def test_a_picture_another_model_looks_at_fetches_nothing(self):
        self.models["eyes.gguf"] = self.eyes
        data = self.ask()
        self.assertEqual(data["vision_model"], self.eyes)
        self.assertEqual(self.missing(), [])
        self.assertFalse(data["_chat_preparation"].vision)
        self.assertTrue(data["_review_preparation"].vision)

    def test_a_picture_described_by_a_captioner_fetches_nothing(self):
        data = self.ask()
        self.assertIn("A red fox.", str(data["history"]))
        self.assertEqual(self.missing(), [])

    def test_a_picture_kept_for_the_tools_fetches_nothing(self):
        data = self.ask(vision=False)
        self.assertIsNotNone(data["image_reference"])
        self.assertEqual(self.missing(), [])

    def test_a_model_with_its_reader_here_looks_itself(self):
        with patch.object(
            api_runtime,
            "configured_chat_model",
            return_value=("chat/eyes.gguf", {"path": self.eyes}),
        ):
            data = self.ask()
        self.assertTrue(data["_chat_preparation"].vision)
        self.assertNotIn("vision_model", data)


class Engine:
    """The Chat pipeline without llama.cpp: it notes what is loaded and asked."""

    vision_projector = llm = None
    model_settings = "none"

    def __init__(self):
        self.loaded, self.read = [], []

    def load_base_model(self, model, *, vision, **_options):
        self.loaded.append((Path(model).name, vision))
        self.vision_projector = "reader" if vision else None
        self.llm, self.model_settings = SimpleNamespace(), model

    def turn_vision(self, _model, vision, _values):
        return vision

    def current_model_settings(self, model, **_options):
        return model

    def left_the_card(self):
        return False

    def use_request_settings(self, _values):
        pass

    def complete_text(self, messages, check_cancelled=None):
        self.read.append(messages[0]["content"])
        return f"The gate opens at {len(self.read)} o'clock."


class DocumentTests(PathCase):
    def send(self, raw, *, reader=None):
        """The answer's messages and the engine, for a PDF sent to the blind model."""
        jobs, engine, sent = [], Engine(), []
        body = {
            "model": "blind",
            "messages": [{"role": "user", "content": "When does the gate open?"}],
            "rf_attachments": [{"name": "scan.pdf", "data": b64encode(raw).decode()}],
            "rf_own_reader": False,
        }
        if reader:
            body["rf_reader"] = {"model": reader, "pictures": []}

        def complete(_llm, data, _job, _model, **options):
            sent.append((data["messages"], options["attachment_sources"]))
            return "answer"

        def submit(run):
            jobs.append(run)
            return SimpleNamespace(cancelled=Event())

        with (
            patch.object(api_runtime, "submit", side_effect=submit),
            patch.object(api_runtime, "chat_completion", side_effect=complete),
            patch.object(model_preparation.preparation_service, "submit") as download,
            patch.dict(
                sys.modules,
                {
                    "ruinedfooocus.features.generation.pipelines": SimpleNamespace(
                        update=lambda _data: engine
                    )
                },
            ),
            patch(
                "ruinedfooocus.features.generation.pipelines",
                SimpleNamespace(update=lambda _data: engine),
                create=True,
            ),
        ):
            job = api_runtime.chat(body, {"path": self.blind})
            jobs[0].prepare(job)
            self.assertEqual(jobs[0](job, 1), "answer")
            download.assert_not_called()
        return engine, *sent[0]

    def test_a_pdf_with_text_is_read_without_a_reader(self):
        engine, messages, _ = self.send(pdf("The harbour opens at nine"))
        self.assertEqual(engine.loaded, [("blind.gguf", False)])
        self.assertIn("The harbour opens at nine", json.dumps(messages))

    def test_a_scan_read_by_another_model_arrives_as_text_with_its_page(self):
        with patch(
            "ruinedfooocus.features.chat.document_extraction.page_pictures",
            side_effect=lambda _raw, numbers, **_options: {number: ["anBn"] for number in numbers},
        ):
            engine, messages, sources = self.send(pdf(""), reader=self.eyes)
        self.assertEqual(engine.loaded, [("eyes.gguf", True), ("blind.gguf", False)])
        self.assertEqual(len(engine.read), 1)
        text = json.dumps(messages)
        self.assertIn("The gate opens at 1 o'clock.", text)
        self.assertNotIn("image_url", text)
        excerpt = json.loads(
            next(
                line
                for line in messages[0]["content"].splitlines()
                if line.startswith('{"id": "D1"')
            )
        )
        self.assertEqual(excerpt["page"], 1)
        self.assertIn("[Page 1]", excerpt["text"])
        self.assertEqual([source["name"] for source in sources], ["scan.pdf"])

    def test_a_scan_nobody_can_read_says_so(self):
        with self.assertRaisesRegex(ValueError, "no text, only pictures"):
            self.send(pdf(""))


class ReaderRouteTests(PathCase):
    def test_get_picture_reader_states_and_helper(self):
        self.models["eyes.gguf"] = self.eyes
        self.assertEqual(chat.get_picture_reader("eyes.gguf")["state"], "installed")
        found = chat.get_picture_reader("blind.gguf")
        self.assertEqual(found["state"], "available")
        self.assertEqual(found["reader"], {"filename": "mmproj-blind.gguf", "bytes": 1234})
        self.assertEqual(found["helper"], "eyes.gguf")
        with patch.dict(shared.settings.default_settings, {"llama_mmproj": "None"}):
            self.assertEqual(chat.get_picture_reader("blind.gguf")["state"], "none")

    def test_get_picture_reader_uses_discovery_and_reports_unknown(self):
        del self.manager.DOWNLOADABLE_FILES["vision/mmproj-blind.gguf"]
        discovered = {
            "url": "https://host/found.gguf",
            "filename": "mmproj-blind-F16.gguf",
            "bytes": 77,
            "sha256": "b" * 64,
        }
        with (
            patch("ruinedfooocus.server.routes.system._offline", return_value=False),
            patch.object(model_discovery, "find_projector", return_value=discovered),
        ):
            found = chat.get_picture_reader("blind.gguf")
        self.assertEqual(found["state"], "available")
        self.assertEqual(found["reader"], {"filename": "mmproj-blind-F16.gguf", "bytes": 77})
        with patch("ruinedfooocus.server.routes.system._offline", return_value=True):
            self.assertEqual(chat.get_picture_reader("blind.gguf")["state"], "unknown")
        with (
            patch("ruinedfooocus.server.routes.system._offline", return_value=False),
            patch.object(model_discovery, "find_projector", side_effect=OSError("down")),
        ):
            self.assertEqual(chat.get_picture_reader("blind.gguf")["state"], "unknown")

    def test_download_picture_reader_validates_and_starts_download(self):
        from fastapi import HTTPException

        with (
            patch.object(model_routes, "_require_online"),
            patch.object(model_routes, "start_download", return_value={"started": True}) as start,
        ):
            self.assertEqual(
                chat.download_picture_reader(chat.ReaderDownloadRequest(model="blind.gguf")),
                {"started": True},
            )
            req = start.call_args.args[0]
            self.assertEqual(
                (req.filename, req.path_key, req.sha256),
                ("mmproj-blind.gguf", "path_vision", "a" * 64),
            )
        with (
            patch.object(model_routes, "_require_online"),
            patch.object(chat, "_published_reader", return_value=("unknown", None)),
            self.assertRaises(HTTPException) as err,
        ):
            chat.download_picture_reader(chat.ReaderDownloadRequest(model="blind.gguf"))
        self.assertEqual(err.exception.status_code, 502)
        with (
            patch.object(model_routes, "_require_online"),
            patch.object(chat, "_published_reader", return_value=("none", None)),
            self.assertRaises(HTTPException) as err,
        ):
            chat.download_picture_reader(chat.ReaderDownloadRequest(model="blind.gguf"))
        self.assertEqual(err.exception.status_code, 404)


class PipelineVisionGuardTests(PathCase):
    def test_sees_requires_reader_file_on_disk(self):
        from tests.test_chat_turns import pipeline_module

        llama_pipeline = pipeline_module()
        self.assertFalse(llama_pipeline.pipeline.sees(self.blind))
        self.assertTrue(llama_pipeline.pipeline.sees(self.eyes))

    def test_process_does_not_attach_image_when_vision_is_disabled(self):
        from tests.test_chat_turns import pipeline_module

        llama_pipeline = pipeline_module()
        sent = []

        class StubLLM:
            def reasoning_state(self, _req):
                return {}

            def handle_chat_completions(self, request_body, callback):
                sent.append(request_body["messages"])
                callback({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})

        pipe = llama_pipeline.pipeline.__new__(llama_pipeline.pipeline)
        pipe.llm = StubLLM()
        pipe.vision_projector = "reader"
        pipe.loaded_paths = (Path(self.eyes),)
        pipe.model_settings = object()
        worker_stub = SimpleNamespace(
            add_result=lambda *a, **k: None,
            check_interrupt=lambda *a, **k: None,
        )
        base = {
            "task_id": 1,
            "model": self.eyes,
            "system": "",
            "history": [{"role": "user", "content": "describe"}],
            "image_reference": Image.new("RGB", (8, 8)),
            "vision_enabled": False,
        }
        with (
            patch.object(llama_pipeline, "worker", worker_stub),
            patch.object(llama_pipeline, "attach_image") as attach,
            patch.object(pipe, "load_base_model"),
            patch.object(pipe, "use_request_settings"),
            patch.object(pipe, "turn_vision", return_value=True),
            patch.object(pipe, "current_model_settings", return_value=pipe.model_settings),
            patch.object(pipe, "left_the_card", return_value=False),
            patch.object(pipe, "image_tool_capability", return_value={"available": False}),
            patch.object(pipe, "_small_model", return_value=False),
        ):
            pipe.process(dict(base))
            attach.assert_not_called()
            pipe.process({**base, "vision_enabled": True})
            attach.assert_called_once()
        self.assertEqual(len(sent), 2)


if __name__ == "__main__":
    unittest.main()
