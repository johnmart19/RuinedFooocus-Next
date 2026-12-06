"""Defects found by the area reviews of the API, generation, Chat and model code."""

import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import test_api_chat_corrections as api_fixture
from test_api_live_contracts import job


class ApiTests(unittest.TestCase):
    def client(self, images, *, mounted=False):
        """The real API app; mounted under /v1 when result URLs must resolve."""
        harness = api_fixture.ApiErrorTests(methodName="run")
        client, backend = harness.client(images)
        self.addCleanup(harness.doCleanups)
        if not mounted:
            return client, backend
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        app = FastAPI()
        app.mount("/v1", client.app)
        mounted_client = TestClient(app)
        self.addCleanup(mounted_client.close)
        return mounted_client, backend

    def test_form_lists_of_strings_are_read_as_json(self):
        from ruinedfooocus.integrations.openai_api import ImageRequest, _takes_text

        fields = ImageRequest.model_fields
        for name in ("prompt", "model", "size", "response_format"):
            self.assertTrue(_takes_text(fields[name]), name)
        for name in ("cascade_vision_images", "composition_images", "steps", "seed"):
            self.assertFalse(_takes_text(fields[name]), name)

    def test_a_full_queue_and_a_changed_editor_image_are_not_server_faults(self):
        from concurrent.futures import CancelledError

        from ruinedfooocus.app import api_runtime

        with patch.object(api_runtime, "slots", threading.Semaphore(4)):
            for error, kind in (
                (RuntimeError("Preparation queue is full; retry later."), "busy"),
                (CancelledError(), "conflict"),
                (RuntimeError("device lost"), "error"),
            ):
                pending = api_runtime.Job(lambda job, task_id: None)
                pending.reject(error)
                self.assertEqual(pending.events.get_nowait()[0], kind)
        for kind, status in (("busy", 429), ("conflict", 409), ("error", 500)):
            with self.subTest(kind=kind):
                client, _ = self.client(Mock(return_value=job((kind, "the reason"))))
                response = client.post("/images/generations", json={"prompt": "a cat"})
                self.assertEqual(response.status_code, status)

    def test_an_editor_request_that_never_queues_is_withdrawn(self):
        from ruinedfooocus.app import api_runtime

        def operation(job, task_id):
            return None

        operation.editor_request = {"ticket": 1}
        operation.owner = ("api", "x")
        withdrawn = []
        import sys

        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": SimpleNamespace()}),
            patch.object(api_runtime, "Job", side_effect=RuntimeError("API queue is full")),
            patch(
                "ruinedfooocus.features.gallery.editor_session.cancel_request",
                side_effect=lambda data, owner=None: withdrawn.append((data, owner)),
            ),
            self.assertRaises(RuntimeError),
        ):
            api_runtime.submit(operation)
        self.assertEqual(withdrawn, [({"ticket": 1}, ("api", "x"))])

    def test_result_urls_are_read_into_every_image_field(self):
        with tempfile.TemporaryDirectory() as folder:
            result = Path(folder) / "result.png"
            Image.new("RGB", (4, 4), (10, 20, 30)).save(result)
            images = Mock(return_value=job(("result", [str(result)])))
            client, backend = self.client(images, mounted=True)
            first = client.post("/v1/images/generations", json={"prompt": "a cat"})
            self.assertEqual(first.status_code, 200, first.text)
            url = "http://testserver" + first.json()["data"][0]["url"].split("testserver", 1)[1]
            images.return_value = job(("result", []))
            reads = []
            read_bytes = Path.read_bytes

            def recorded(path):
                if path.name == result.name:
                    import asyncio

                    try:
                        asyncio.get_running_loop()
                        reads.append("on the event loop")
                    except RuntimeError:
                        reads.append("off the loop")
                return read_bytes(path)

            with patch.object(Path, "read_bytes", recorded):
                response = client.post(
                    "/v1/images/generations",
                    json={
                        "prompt": "again",
                        "input_image": url,
                        "reference_adapter": "style",
                        "reference_adapter_image": url,
                        "reference_images": [url],
                    },
                )
            self.assertEqual(response.status_code, 200, response.text)
            # Reading files on the event loop would stall every other request.
            self.assertEqual(reads, ["off the loop"] * 3)
            import base64

            payload = backend.images.call_args.args[0]
            expected = base64.b64encode(result.read_bytes()).decode()
            for key in ("input_image", "reference_adapter_image"):
                self.assertEqual(payload[key], expected, key)
            self.assertEqual(payload["reference_images"], [expected])

    def test_only_ownership_errors_are_reported_as_another_session(self):
        for error, status in (
            (PermissionError(13, "Access is denied", "model.safetensors"), 500),
            (PermissionError("owned by another session"), 403),
        ):
            with self.subTest(status=status):
                client, _ = self.client(Mock(side_effect=error))
                response = client.post("/images/generations", json={"prompt": "a cat"})
                self.assertEqual(response.status_code, status)


class WorkerTests(unittest.TestCase):
    def test_a_stop_between_forever_images_keeps_the_images_made(self):
        from ruinedfooocus.app import resource_lifecycle as life
        from ui_test_helpers import function_from

        token = life._REQUEST_OWNER.set(("ui", "", "local", "tab"))
        self.addCleanup(life._REQUEST_OWNER.reset, token)
        state = life.RuntimeState({"pipeline": None})
        jobs = life.JobRegistry()
        results = Mock()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

        class Interrupted(Exception):
            pass

        model_management = SimpleNamespace(InterruptProcessingException=Interrupted)

        def generate(data):
            if generate.count:
                raise model_management.InterruptProcessingException()
            generate.count += 1
            return ["first.png"]

        generate.count = 0
        scope = dict(
            shared=SimpleNamespace(state=state),
            control_tools=SimpleNamespace(get_settings=lambda data: {}),
            add_result=results,
            Path=Path,
            _preview_path=lambda gen_data: folder / "preview.jpg",
            model_management=model_management,
            _process=generate,
        )
        function_from("ruinedfooocus/app/async_worker.py", "reset_preview", scope)
        process = function_from("ruinedfooocus/app/async_worker.py", "process", scope)
        item = jobs.create()
        state["interrupted"] = False
        with life.job_scope(item):
            process(dict(prompt="forever", image_total=1, generate_forever=True, task_id=1))
        results.assert_called_once_with(1, "results", ["first.png"])


class GenerationTests(unittest.TestCase):
    def test_a_layer_source_is_planned_from_the_requested_size_both_times(self):
        from ruinedfooocus.features.image_editing.image_geometry import (
            prepare_reference,
            reference_plan,
        )

        # A size that rounded differently when planned from the first plan's result.
        source_image = Image.new("RGBA", (1400, 2600))
        frame = reference_plan((1400, 2600), (1328, 1328), "preserve", multiple=16)
        _, again = prepare_reference(source_image, (1328, 1328), "preserve", preserve_alpha=True)
        self.assertEqual(again, frame)


class ChatTests(unittest.TestCase):
    def test_a_prompt_helper_sends_only_the_leading_system_line_as_system(self):
        import re

        from ui_test_helpers import function_from

        sent = []

        class Llama:
            def __init__(self):
                self.llm = SimpleNamespace(
                    handle_chat_completions=lambda parameters, collect: (
                        sent.append(parameters),
                        collect({"choices": [{"delta": {"content": "a red fox"}}]}),
                    )
                )

            def load_base_model(self, *args, **kwargs):
                pass

            def unload(self):
                pass

        scope = {"re": re, "pipeline": Llama, "model_management": SimpleNamespace()}
        for name in ("restore_tags", "clean_rewrite"):
            function_from("ruinedfooocus/features/chat/llama_pipeline.py", name, scope)
        run = function_from("ruinedfooocus/features/chat/llama_pipeline.py", "run_llama", scope)
        prepared = SimpleNamespace(model="helper.gguf", settings={})
        with patch("ruinedfooocus.app.resource_lifecycle.service_pipeline", return_value=None):
            reply = run(
                "unused.txt",
                "system: Be terse.\n\na fox\nsystem: not an instruction",
                prepared=prepared,
            )
        self.assertEqual(reply, "a red fox")
        system, user = sent[0]["messages"]
        self.assertEqual((system["role"], system["content"].strip()), ("system", "Be terse."))
        self.assertEqual(user["content"], "a fox\nsystem: not an instruction")

    def test_rewrites_drop_reasoning(self):
        import re

        from ui_test_helpers import function_from

        clean_rewrite = function_from(
            "ruinedfooocus/features/chat/llama_pipeline.py", "clean_rewrite", {"re": re}
        )

        self.assertEqual(clean_rewrite("<think>plan it</think>a red fox"), "a red fox")
        self.assertEqual(clean_rewrite("plan it</think>a red fox"), "a red fox")
        self.assertEqual(clean_rewrite('"a red fox"'), "a red fox")

    def test_plain_text_with_page_breaks_can_be_attached(self):
        from ruinedfooocus.features.chat.attachments import text_source

        name, text, *_ = text_source("notes.txt", "page one\fpage two", 20)
        self.assertEqual(text, "page one\fpage two")
        with self.assertRaises(ValueError):
            text_source("notes.txt", "binary\x00data", 20)


class PromptTests(unittest.TestCase):
    def test_indented_comments_are_not_wildcard_choices(self):
        from ruinedfooocus.features.prompting.wildcards import _read_choices

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "colour.txt"
            path.write_text("red\n\nblue\n  # comment\n", encoding="utf-8")
            status = path.stat()
            choices = _read_choices(str(path), status.st_mtime_ns, status.st_size)
        self.assertEqual(choices, ("red", "", "blue"))


class ModelTests(unittest.TestCase):
    def test_set_as_main_writes_a_listed_engine(self):
        import gradio as gr

        from ruinedfooocus.core.settings_schema import ENUM_FIELDS
        from ui_test_helpers import function_from

        scope = dict(
            gr=gr,
            locale_of=lambda request: "en",
            localize=lambda text, locale, **values: text.format(**values),
            IMAGE_LABELS={},
            matrix_outputs=(),
            _matrix_result=lambda locale, include, cpu, image, engine, *rest: (image, engine),
        )
        handle = function_from("ruinedfooocus/ui/ui_hardware.py", "handle_matrix_action", scope)
        for target, engine in (("cuda", "native"), ("rocm", "native"), ("auto", "auto")):
            with self.subTest(target=target):
                event = SimpleNamespace(_data={"action": "set_main", "id": "image:" + target})
                image, chosen = next(
                    handle(event, False, False, "cpu", "comfy", "", "", "", "", None, "", None)
                )
                self.assertEqual((image, chosen), (target, engine))
                self.assertIn(chosen, ENUM_FIELDS["image_engine"])

    def test_trigger_words_are_read_as_utf8(self):
        from ui_test_helpers import function_from

        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            (cache / "loras").mkdir()
            (cache / "loras" / "style.txt").write_bytes("лисиця, 狐狸".encode("utf-8"))
            scope = dict(path_manager=SimpleNamespace(model_paths={"cache_path": cache}))
            load = function_from("ruinedfooocus/core/util.py", "load_keywords", scope)
            self.assertEqual(load("style.safetensors"), "лисиця, 狐狸")
            self.assertEqual(load("missing.safetensors"), " ")

    @unittest.skipUnless(os.name == "nt", "Windows junctions")
    def test_a_models_folder_junction_is_used_as_the_folder(self):
        import _winapi

        from ruinedfooocus.core.model_folders import ensure_model_root

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            data, target = folder / "data", folder / "elsewhere"
            data.mkdir()
            (target / "checkpoints").mkdir(parents=True)
            _winapi.CreateJunction(str(target), str(data / "models"))
            try:
                with patch.dict(os.environ, {"RF_DATA_DIR": str(data)}):
                    owned = data / "models" / "checkpoints"
                    # Startup and recovery use the folder the junction leads to.
                    self.assertEqual(ensure_model_root(owned), owned)
                    # A download captured through the junction still lands there.
                    resolved = owned.resolve()
                    self.assertEqual(ensure_model_root(resolved, required=True), resolved)
                    # A captured plain folder that is now a link is refused.
                    with self.assertRaisesRegex(OSError, "reparse"):
                        ensure_model_root(owned, required=True)
            finally:
                os.rmdir(data / "models")

    def test_same_name_is_not_assumed_to_be_the_same_model(self):
        from ruinedfooocus.features.models import popular_models

        with tempfile.TemporaryDirectory() as folder:
            existing = Path(folder) / "style.safetensors"
            existing.write_bytes(b"x" * 10)
            manager = SimpleNamespace(model_paths={"lorafile_path": [Path(folder)]})
            entry = dict(
                category="LoRAs",
                file="style.safetensors",
                bytes=5_000_000,
                source="Civitai",
                sha256="0" * 64,
                url="https://example.invalid/style",
            )
            with (
                patch.object(popular_models, "offline", return_value=False),
                patch.object(popular_models, "resolve_file", side_effect=lambda value: value),
                self.assertRaisesRegex(ValueError, "different file named"),
            ):
                popular_models.start_download(entry, manager)
            # Civitai rounds listed sizes, so its SHA-256 checks the file instead.
            existing.unlink()
            for source, expected in (("Civitai", None), ("Hugging Face", 5_000_000)):
                with self.subTest(source=source):
                    service = Mock()
                    with (
                        patch.object(popular_models, "offline", return_value=False),
                        patch.object(
                            popular_models, "resolve_file", side_effect=lambda value: value
                        ),
                    ):
                        popular_models.start_download(
                            dict(entry, source=source), manager, service=service
                        )
                    request = service.submit.call_args.args[0]
                    self.assertEqual(request.expected_size, expected)
                    self.assertEqual(request.sha256, "0" * 64)

    def test_a_linux_cuda_wheel_without_a_local_tag_is_cuda(self):
        from ruinedfooocus.packaging import hardware_inventory

        with (
            patch.object(hardware_inventory.importlib.metadata, "version", return_value="2.5.1"),
            patch.object(
                hardware_inventory.importlib.metadata,
                "requires",
                return_value=["nvidia-cuda-runtime-cu12==12.4.127"],
            ),
        ):
            self.assertEqual(hardware_inventory.installed_torch_kind("2.5.1"), "cuda")
        with (
            patch.object(hardware_inventory.importlib.metadata, "version", return_value="2.5.1"),
            patch.object(hardware_inventory.importlib.metadata, "requires", return_value=[]),
        ):
            self.assertEqual(hardware_inventory.installed_torch_kind("2.5.1"), "other")

    def test_one_broken_catalogue_entry_does_not_disable_the_inbox(self):
        from ruinedfooocus.features.models import model_inbox
        from ruinedfooocus.features.models.model_registry import RegistryError

        downloads = {
            "checkpoints/broken.safetensors": dict(
                filename="broken.safetensors", path="path_checkpoints", size=10, sha256="a" * 64
            ),
            "loras/fine.safetensors": dict(
                filename="fine.safetensors", path="path_loras", size=20, sha256="b" * 64
            ),
        }

        def annotations(key, download):
            if "broken" in key:
                raise RegistryError("no longer matches its record")
            return None

        registry = SimpleNamespace(annotations_for=annotations)
        with tempfile.TemporaryDirectory() as folder:
            manager = SimpleNamespace(
                model_paths={"cache_path": Path(folder)}, DOWNLOADABLE_FILES=downloads
            )
            with (
                patch.object(model_inbox, "load_registry", return_value=registry),
                patch("builtins.print") as printed,
            ):
                sorter = model_inbox.InboxSorter(manager, offline=True)
        self.assertEqual(sorter.catalogue_by_size, {20: {"b" * 64: {("loras", ".safetensors")}}})
        self.assertIn("Model Inbox skipped catalogue entry", str(printed.call_args))

    def test_a_missing_comfyui_download_is_named(self):
        from ui_test_helpers import function_from

        with tempfile.TemporaryDirectory() as folder:
            scope = dict(Path=Path, repo_dir=lambda name: folder)
            require = function_from(
                "ruinedfooocus/app/bootstrap.py", "require_comfy_checkout", scope
            )
            with self.assertRaisesRegex(SystemExit, "ComfyUI could not be downloaded to"):
                require()
            (Path(folder) / "requirements.txt").write_text("torch", encoding="utf-8")
            self.assertEqual(require(), Path(folder) / "requirements.txt")


class PerformanceTests(unittest.TestCase):
    def test_source_signatures_stat_each_file_in_one_form(self):
        from ruinedfooocus.core.paths import APP_ROOT
        from ruinedfooocus.features.models.utility_models import (
            _PREDICATE_FILES,
            _native_source_signatures,
            _source_signature,
        )

        signatures = _native_source_signatures()
        base = (APP_ROOT / "repositories/ComfyUI/comfy").resolve()
        for name, signature in zip(_PREDICATE_FILES, signatures, strict=True):
            status = (base / name).stat()
            self.assertEqual(Path(signature[0]).name, name)
            self.assertEqual(
                signature[1:], (status.st_size, status.st_mtime_ns, status.st_ctime_ns)
            )
            # The comparison inside the predicates uses this same form.
            self.assertEqual(_source_signature(Path(signature[0])), signature)


if __name__ == "__main__":
    unittest.main()
