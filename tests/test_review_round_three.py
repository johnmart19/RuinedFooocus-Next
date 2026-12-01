"""Defects found by the area reviews of the API, generation, Chat and model code."""

import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def source(path):
    return (ROOT / path).read_text(encoding="utf-8")


class ApiTests(unittest.TestCase):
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
                job = api_runtime.Job(lambda job, task_id: None)
                job.reject(error)
                self.assertEqual(job.events.get_nowait()[0], kind)
        api = source("ruinedfooocus/integrations/openai_api.py")
        self.assertIn('if kind == "busy":\n                    raise HTTPException(429', api)
        self.assertIn('if kind == "conflict":\n                    raise HTTPException(409', api)

    def test_an_editor_request_that_never_queues_is_withdrawn(self):
        from ruinedfooocus.app import api_runtime

        def operation(job, task_id):
            return None

        operation.editor_request = {"ticket": 1}
        operation.owner = ("api", "x")
        withdrawn = []
        import sys
        from types import SimpleNamespace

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

    def test_image_tool_runs_keep_the_chat_model_and_report_their_error(self):
        runtime = source("ruinedfooocus/app/api_runtime.py")
        self.assertIn('run.owner, run.resource_group = owner, "chat"', runtime)
        self.assertIn("_raise_errors=True", runtime)
        worker = source("ruinedfooocus/app/async_worker.py")
        self.assertIn('if "_api_job" in gen_data or gen_data.get("_raise_errors"):', worker)
        # UI LoRAs follow the UI checkpoint only.
        self.assertIn(
            'loras = defaults.get("loras", []) if same_recipe_checkpoint else []', runtime
        )

    def test_uploaded_urls_are_read_off_the_loop_for_every_image_field(self):
        api = source("ruinedfooocus/integrations/openai_api.py")
        helper = api[api.index("    def inline_inputs(payload):") :]
        helper = helper[: helper.index("    async def http_error")]
        self.assertIn('payload["reference_adapter_image"] = inline_image(', helper)
        self.assertIn("await asyncio.to_thread(inline_inputs, payload)", api)
        self.assertIn("with assets_lock:", api)
        self.assertEqual(api.count("token = publish_asset(path)"), 3)

    def test_only_ownership_errors_are_reported_as_another_session(self):
        api = source("ruinedfooocus/integrations/openai_api.py")
        submit = api[api.index("    def submit(operation, *args, **kwargs):") :]
        submit = submit[: submit.index("except CancelledError")]
        self.assertLess(submit.index("if error.errno is not None:"), submit.index("403"))


class WorkerTests(unittest.TestCase):
    def test_a_stop_between_forever_images_keeps_the_images_made(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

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
    def test_hires_output_saves_the_first_pass_size_for_replay(self):
        pipeline = source("ruinedfooocus/features/generation/image_pipeline.py")
        self.assertIn('gen_data["_hires_base_size"] = pass_one', pipeline)
        worker = source("ruinedfooocus/app/async_worker.py")
        self.assertIn('gen_data.pop("_hires_base_size", None)', worker)
        self.assertIn('prompt["generation_width"], prompt["generation_height"] = gen_data[', worker)
        block = worker[
            worker.index('if gen_data.get("_hires_base_size") and "size_plan" not in prompt:') :
        ]
        self.assertIn('prompt["width"], prompt["height"] = _pixel_size(x)', block[:500])
        from ruinedfooocus.features.generation.size_plan import replay_size

        saved = {"width": 2880, "height": 1616, "generation_width": 1920, "generation_height": 1080}
        self.assertEqual(replay_size(saved), (1920, 1080))

    def test_a_layer_source_is_planned_from_the_requested_size_both_times(self):
        from PIL import Image

        from ruinedfooocus.features.image_editing.image_geometry import (
            prepare_reference,
            reference_plan,
        )

        # A size that rounded differently when planned from the first plan's result.
        source_image = Image.new("RGBA", (1400, 2600))
        frame = reference_plan((1400, 2600), (1328, 1328), "preserve", multiple=16)
        _, again = prepare_reference(source_image, (1328, 1328), "preserve", preserve_alpha=True)
        self.assertEqual(again, frame)
        layered = source("ruinedfooocus/features/generation/layered.py")
        self.assertIn("source, (width, height), resize_mode, preserve_alpha=True", layered)
        pipeline = source("ruinedfooocus/features/generation/image_pipeline.py")
        self.assertIn("*layered_target,", pipeline)

    def test_metadata_replay_does_not_carry_the_old_size_plan(self):
        metadata = source("ruinedfooocus/features/generation/request_metadata.py")
        replay = metadata[metadata.index("    result.update(render_values(meta))") :][:400]
        self.assertIn('for key in ("size_plan", "generation_width", "generation_height"):', replay)


class ChatTests(unittest.TestCase):
    def test_a_turn_without_a_reply_leaves_no_lone_user_message(self):
        ui = source("ruinedfooocus/features/chat/ui.py")
        self.assertIn("def withdrawn_turn():", ui)
        self.assertGreaterEqual(ui.count("withdrawn_turn()"), 5)
        error = ui[ui.index('if isinstance(product, dict) and product.get("error"):') :][:600]
        self.assertIn("**withdrawn_turn()", error)

    def test_stop_ends_a_plain_reply(self):
        ui = source("ruinedfooocus/features/chat/ui.py")
        self.assertIn("reply_tasks[ui_request_owner(request)] = task_id", ui)
        self.assertIn("def stop_plain_reply(", ui)
        self.assertIn("worker.interrupt_processing(task_id)", ui)
        self.assertNotIn(
            "if attachments is not None or ui_turn is not None:\n"
            "                yield {attachment_controls.stop_reply",
            ui,
        )

    def test_history_starts_on_a_user_message_and_keeps_tool_replies(self):
        chat = source("ruinedfooocus/features/chat/llama_pipeline.py")
        self.assertIn('while history_len < -1 and h[history_len].get("role") != "user":', chat)
        self.assertIn(
            'chat.append({"role": "assistant", "content": said or "Image generated."})', chat
        )
        self.assertIn("prompt = prompt[system.end() :]", chat)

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
        hardware = source("ruinedfooocus/ui/ui_hardware.py")
        self.assertIn('eng_choice = "auto" if target == "auto" else "native"', hardware)
        # Profiles saved with the old value still mark their main row.
        self.assertEqual(hardware.count('image_engine_choice in ("auto", "native", "comfy")'), 2)
        from ruinedfooocus.core.settings_schema import ENUM_FIELDS

        self.assertIn("native", ENUM_FIELDS["image_engine"])

    def test_trigger_words_are_saved_and_read_as_utf8(self):
        handler = source("ruinedfooocus/features/models/model_handler.py")
        self.assertIn('save_bytes(txtcheck, ", ".join(keywords).encode("utf-8"))', handler)
        self.assertIn("txtcheck.stat().st_size == 0", handler)
        util = source("ruinedfooocus/core/util.py")
        self.assertIn('return raw.decode("utf-8")', util)

    def test_a_stale_cache_file_does_not_block_a_new_copy(self):
        for path in (
            "ruinedfooocus/features/models/gpu_optimizer.py",
            "ruinedfooocus/features/models/checkpoint_tools.py",
        ):
            text = source(path)
            self.assertNotIn('raise FileExistsError(f"Already exists: {target.name}")', text)
            self.assertIn("stale.unlink()", text)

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

    def test_saved_model_folders_apply_to_the_image_model_lists(self):
        settings = source("ruinedfooocus/ui/ui_settings.py")
        publish = settings[settings.index("        def publish_paths():") :][:1200]
        self.assertIn("path_manager.model_paths = refresh()", publish)
        self.assertIn("models.set_folders(path_manager)", publish)
        self.assertIn("target=models.update_all_models", publish)

    def test_same_name_is_not_assumed_to_be_the_same_model(self):
        from types import SimpleNamespace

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
        self.assertIn(
            'expected_size = None if entry.get("source") == "Civitai"',
            source("ruinedfooocus/features/models/popular_models.py"),
        )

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

    def test_inbox_and_first_run_failures_are_narrow_and_named(self):
        inbox = source("ruinedfooocus/features/models/model_inbox.py")
        self.assertIn("Model Inbox skipped catalogue entry", inbox)
        bootstrap = source("ruinedfooocus/app/bootstrap.py")
        self.assertIn("ComfyUI could not be downloaded to", bootstrap)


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
