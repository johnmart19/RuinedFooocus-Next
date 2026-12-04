"""Chat presentation translates per browser while catalogue identities stay literal."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import gradio as gr

from ruinedfooocus.core.translation_manager import catalogue
from ruinedfooocus.features.chat.ui_load_state import progress_text
from ruinedfooocus.features.chat.ui_model_choices import quant_choices
from ruinedfooocus.features.chat.ui_sampling import active_runtime_status, active_sampling_status
from ui_test_helpers import function_from


@contextmanager
def translated(messages):
    manager = catalogue()
    values = {manager.aliases.get(key, key): value for key, value in messages.items()}
    with patch.dict(manager.translations["ru"], values):
        yield


class ChatUiLocalizationTests(unittest.TestCase):
    def test_caption_projection_preserves_cached_choices_paths_and_exact_values(self):
        path = "D:/Local · Download/model-Q4.gguf"
        choices = [
            ("Q4_K_M · ~1.2 GiB VRAM · Local · D:/Local · Download", path),
            ("Q8_0 · Download", "catalogue.gguf"),
            ("missing-Q4.gguf · Unavailable in this view", "missing-Q4.gguf"),
        ]
        with translated(
            {
                "Local": "Локально",
                "Download": "Скачать",
                "Unavailable in this view": "Недоступно здесь",
            }
        ):
            rendered = quant_choices(choices, "ru")
            self.assertEqual(
                rendered[0], ("Q4_K_M · ~1.2 GiB VRAM · Локально · D:/Local · Download", path)
            )
            self.assertEqual(rendered[1], ("Q8_0 · Скачать", "catalogue.gguf"))
            self.assertEqual(rendered[2], ("missing-Q4.gguf · Недоступно здесь", "missing-Q4.gguf"))
            self.assertEqual(quant_choices(choices, "en"), choices)
        self.assertEqual(choices[0][0], "Q4_K_M · ~1.2 GiB VRAM · Local · D:/Local · Download")

    def test_download_updates_localize_template_and_keep_progress_numbers(self):
        status, bar = object(), object()
        fn = function_from(
            "ruinedfooocus/features/chat/ui.py",
            "download_update",
            dict(
                gr=gr,
                action_updates=lambda *args: {},
                request_locale=lambda: "ru",
                preparation_status=status,
                llama_download=bar,
            ),
        )
        with translated(
            {
                "Verifying model…": "Проверка модели…",
                "Downloading: {amount} · Speed: {speed:.1f} MB/s": "Загрузка: {amount} · Скорость: {speed:.1f} МБ/с",
            }
        ):
            self.assertEqual(fn((None, None, 0))[status], "Проверка модели…")
            update = fn((25, 100, 2000000))
            self.assertEqual(update[status], "Загрузка: 25% · Скорость: 2.0 МБ/с")
            self.assertIn('value="25.0"', update[bar]["value"])

    def test_phase_progress_uses_locale_and_keeps_unknown_diagnostics_escaped(self):
        with translated(
            {
                "Downloading runtime…": "Загрузка среды…",
                "Model loading progress": "Ход загрузки модели",
            }
        ):
            message, bar = progress_text(
                {"phase": "downloading_runtime", "runtime": {"tag": "b123", "backend": "Vulkan"}},
                locale="ru",
            )
            self.assertEqual(message, "Загрузка среды… · b123 · Vulkan")
            self.assertIn('aria-label="Ход загрузки модели"', bar)
            message, _ = progress_text(
                {"phase": "failed", "message": "native <raw> diagnostic"}, locale="ru"
            )
            self.assertEqual(message, "native &lt;raw&gt; diagnostic")

    def test_runtime_and_sampling_translate_labels_without_changing_native_fields(self):
        with translated(
            {
                "Active: {model}": "Активна: {model}",
                "Runtime: {runtime}": "Среда: {runtime}",
                "Backend selection: {reason}": "Выбор среды: {reason}",
                "Recommended settings": "Рекомендуемые настройки",
                "{title} · active model": "{title} · активная модель",
                "Effective value": "Действующее значение",
                "Publisher / verified variant": "Издатель / проверенный вариант",
                "Other values use runtime defaults.": "Остальные значения заданы средой.",
            }
        ):
            text = active_runtime_status(
                "literal-Q4.gguf",
                {
                    "runtime_name": "llama.cpp",
                    "runtime_label": "b123",
                    "fallback_reason": "native diagnostic",
                },
                locale="ru",
            )
            self.assertIn("Активна: literal-Q4.gguf", text)
            self.assertIn("Среда: llama.cpp · b123", text)
            self.assertIn("Выбор среды: native diagnostic", text)
            text = active_sampling_status(
                {
                    "status": "publisher_defaults",
                    "effective": {"temperature": 0.7},
                    "origins": {"temperature": "publisher_defaults"},
                },
                locale="ru",
            )
            self.assertIn("Рекомендуемые настройки · активная модель", text)
            self.assertIn("| temperature | 0.7 | Издатель / проверенный вариант |", text)
            self.assertIn("Действующее значение", text)

    def test_ready_load_localizes_filename_template_and_button(self):
        names = (
            "llama_model_status",
            "llama_use",
            "cancel_load",
            "llama_active_model",
            "chat_reasoning_capability",
            "active_status",
            "sampling_status",
            "preparation_status",
            "llama_msg",
            "llama_download",
        )
        components = {name: object() for name in names}
        prepared = SimpleNamespace(model=Path("literal-Q4.gguf"), present=True, settings={})
        operation = SimpleNamespace(current=lambda: True, load_id="owned-load", task_id=None)
        session = SimpleNamespace(
            select=lambda _: 1, initialized_runtime=None, active=None, selected="literal-Q4.gguf"
        )
        scope = dict(
            components,
            gr=gr,
            Path=Path,
            settings=SimpleNamespace(default_settings={}),
            model_catalogue=lambda _: {"Family": [("Q4", "literal-Q4.gguf")]},
            path_manager=object(),
            local_models=lambda: {},
            capture_model=lambda *args, **kwargs: prepared,
            runtime_selection_key=lambda *args: "key",
            load_operation=lambda *args: nullcontext(operation),
            ModelTransfer=lambda _: SimpleNamespace(result=lambda: None),
            action_updates=lambda *args: {},
            worker=SimpleNamespace(
                add_task=lambda _: "task", task_result=lambda _: ("results", {"ready": True})
            ),
        )
        fn = function_from("ruinedfooocus/features/chat/ui.py", "use_model", scope)
        request = gr.Request(cookies={"rf_ui_locale": "ru"})
        with translated({"Ready: {model}": "Готово: {model}", "Load": "Загрузить"}):
            updates = list(
                fn("literal-Q4.gguf", "Family", "Local models", "Load", session, request)
            )
            ready = next(
                update
                for update in updates
                if update.get(components["llama_msg"], {}).get("interactive")
            )
            self.assertEqual(ready[components["llama_model_status"]], "Готово: literal-Q4.gguf")
            self.assertEqual(ready[components["llama_use"]]["value"], "Загрузить")
        self.assertEqual(session.active, "literal-Q4.gguf")

    def test_unload_wrapper_uses_current_browser_locale_without_an_explicit_request(self):
        names = (
            "llama_model_status",
            "llama_use",
            "llama_active_model",
            "chat_reasoning_capability",
            "active_status",
            "sampling_status",
            "llama_msg",
        )
        components = {name: object() for name in names}
        session = SimpleNamespace(
            active="literal.gguf", initialized_runtime={}, selected="literal.gguf"
        )
        scope = dict(
            components,
            gr=gr,
            request_locale=lambda: "ru",
            worker=SimpleNamespace(
                add_task=lambda _: "task", task_result=lambda _: ("results", {"unloaded": True})
            ),
            action_updates=lambda *args: {components["llama_use"]: gr.update(value="Загрузить")},
        )
        fn = function_from("ruinedfooocus/features/chat/ui.py", "use_model", scope)
        with translated(
            {"Unloading model…": "Выгрузка модели…", "Model unloaded.": "Модель выгружена."}
        ):
            updates = list(fn(None, None, None, "Unload", session))
            self.assertEqual(updates[0][components["llama_model_status"]], "Выгрузка модели…")
            self.assertEqual(updates[1][components["llama_model_status"]], "Модель выгружена.")
        self.assertIsNone(session.active)

    def test_language_refresh_projects_captions_without_changing_selection(self):
        quant, action = object(), object()
        choices = [("Q4_K_M · Local", "literal.gguf")]
        actions = Mock(return_value={action: gr.update(value="Загрузить")})
        session = SimpleNamespace(select=Mock(), selected="literal.gguf")
        fn = function_from(
            "ruinedfooocus/features/chat/ui.py",
            "render_model_captions",
            dict(
                gr=gr,
                llama_quant=quant,
                selection_choices=lambda *args: (choices, "literal.gguf", True),
                model_catalogue=lambda _: {},
                action_updates=actions,
            ),
        )
        with translated({"Local": "Локально"}):
            result = fn("ru", "Local models", "Family", "literal.gguf", session)
        self.assertEqual(result[quant]["choices"], [("Q4_K_M · Локально", "literal.gguf")])
        self.assertNotIn("value", result[quant])
        session.select.assert_not_called()
        actions.assert_called_once_with("literal.gguf", session, locale="ru")


if __name__ == "__main__":
    unittest.main()
