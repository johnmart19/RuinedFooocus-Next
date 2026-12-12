"""Size captions follow each browser without changing dimensions or saved names."""

import ast
import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gradio as gr
from gradio.state_holder import SessionState

from ruinedfooocus.core.translation_manager import catalogue, localize, resolve_locale
from ruinedfooocus.features.models.resolution_dropdown import ResolutionDropdown
from ruinedfooocus.features.models.resolutions import ResolutionSettings
from ui_test_helpers import function_from


SOURCE = Path(__file__).resolve().parents[1] / "ruinedfooocus/ui/app.py"

# These tests cover RF's own size data (publisher and recipe sizes); the order in
# which a model's ComfyUI template canvas leads is tested in
# test_native_resolution_presets.py.
_NO_TEMPLATE = None


def setUpModule():
    global _NO_TEMPLATE
    from unittest.mock import patch as _patch

    _NO_TEMPLATE = _patch(
        "ruinedfooocus.features.generation.comfy_templates.template_size", return_value=None
    )
    _NO_TEMPLATE.start()


def tearDownModule():
    _NO_TEMPLATE.stop()


class ResolutionLocalizationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for name, value in (
            ("RESOLUTIONS_FILE", root / "resolutions.json"),
            ("_custom_file", lambda _: root / "image_sizes.json"),
        ):
            replacement = patch.object(ResolutionSettings, name, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.settings = ResolutionSettings()
        self.performance = SimpleNamespace(
            model_recommendations=SimpleNamespace(
                cached_resolutions=lambda _: ([], None), metadata=lambda _: {}
            ),
            family_preset=lambda family, _: "SDXL" if family == "SDXL" else None,
        )

    def test_all_shipped_captions_translate_and_user_names_remain_literal(self):
        self.settings.save_resolutions(
            {"Generic fallback": (640, 896), "SDXL recommended": (896, 640)}
        )
        saved = self.settings.save_custom("Generic fallback", 896, 640, "SDXL")
        choices = [
            "1024x1024 (SDXL recommended)",
            "832x1216 (Generic fallback)",
            "1152x896 (4:3 · ComfyUI preset)",
            "1216x832 (ComfyUI preset)",
            saved,
            "640x896 (Generic fallback)",
            "896x640 (SDXL recommended)",
            "Custom...",
        ]
        for message in ("{family} recommended", "Generic fallback", "ComfyUI preset"):
            self.assertTrue(message in catalogue().aliases, message)
        for locale in catalogue().manifest["locales"]:
            with self.subTest(locale=locale):
                translated = self.settings.localized_choices(choices, locale)
                self.assertEqual(
                    [entry[1] if isinstance(entry, tuple) else entry for entry in translated],
                    choices,
                )
                self.assertEqual(translated[4:7], choices[4:7])
                self.assertIn(
                    localize("{family} recommended", locale, family="SDXL"), translated[0][0]
                )
                self.assertIn(localize("Generic fallback", locale), translated[1][0])
                self.assertIn("4:3 · " + localize("ComfyUI preset", locale), translated[2][0])
                self.assertIn(localize("ComfyUI preset", locale), translated[3][0])
                self.assertEqual(translated[-1], (localize("Custom", locale) + "...", "Custom..."))
                if locale != "en":
                    for entry in translated[:4]:
                        self.assertNotEqual(entry[0], entry[1])

    def test_actual_load_language_and_model_updates_keep_english_tokens_and_pixel_inputs(self):
        scope = dict(
            gr=gr, resolution_settings=self.settings, performance_settings=self.performance
        )
        model = function_from("ruinedfooocus/ui/app.py", "model_resolution", scope)
        refresh = function_from("ruinedfooocus/ui/app.py", "refresh_resolution_labels", scope)
        renderer = function_from(
            "ruinedfooocus/ui/app.py",
            "localized_renderer",
            dict(gr=gr, resolve_locale=resolve_locale),
        )
        choices, selected, _ = self.settings.model_selection("SDXL", None, True)
        with gr.Blocks(analytics_enabled=False) as app:
            family, checkpoint = gr.Textbox("SDXL"), gr.Textbox("inert.safetensors")
            size = ResolutionDropdown(
                self.settings.localized_choices(choices, "en"), value=selected
            )
            automatic, language = gr.Checkbox(True), gr.Textbox()
            load, change, switch, echo = gr.Button(), gr.Button(), gr.Button(), gr.Button()
            output = gr.Textbox()
            load.click(renderer(refresh, False), [family, checkpoint, size], size)
            change.click(renderer(refresh, True), [language, family, checkpoint, size], size)
            switch.click(model, [family, checkpoint, size, automatic], [size, automatic])
            echo.click(lambda value: value, size, output)
        state = SessionState(app)
        request = gr.Request(cookies={"rf_ui_locale": "uk"}, session_hash="size-localization")

        async def run():
            initial = await app.process_api(
                0, ["SDXL", "inert.safetensors", selected], state=state, request=request
            )
            first = initial["data"][0]
            self.assertEqual(first["value"], selected)
            self.assertIn(
                localize("{family} recommended", "uk", family="SDXL"), first["choices"][0][0]
            )
            tokens = [value for _, value in first["choices"]]
            for locale in ("sv", "de", "uk", "en"):
                update = await app.process_api(
                    1, [locale, "SDXL", "inert.safetensors", selected], state=state, request=request
                )
                payload = update["data"][0]
                self.assertEqual(payload["value"], selected)
                self.assertEqual([value for _, value in payload["choices"]], tokens)
                self.assertIn(
                    localize("{family} recommended", locale, family="SDXL"),
                    payload["choices"][0][0],
                )
                echoed = await app.process_api(3, [selected], state=state, request=request)
                self.assertEqual(echoed["data"], ["1024x1024"])
            switched = await app.process_api(
                2, ["Flux3", "uncached.safetensors", selected, True], state=state, request=request
            )
            self.assertEqual(switched["data"][0]["value"], "1024x1024 (Generic fallback)")
            self.assertIn(localize("Generic fallback", "uk"), switched["data"][0]["choices"][0][0])
            self.assertTrue(switched["data"][1])
            for token in (selected, "1024x1024 (Generic fallback)", "1024x1024"):
                echoed = await app.process_api(3, [token], state=state, request=request)
                self.assertEqual(echoed["data"], ["1024x1024"])
            custom = await app.process_api(
                1,
                ["uk", "Flux3", "uncached.safetensors", "Custom..."],
                state=state,
                request=request,
            )
            self.assertEqual(custom["data"][0]["value"], "Custom...")
            self.assertEqual(custom["data"][0]["choices"][-1][0], localize("Custom", "uk") + "...")

        asyncio.run(run())
        self.assertEqual(catalogue().language, "en")

    def test_language_refresh_registration_only_updates_size_display(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        binding = next(
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "localized_output"
            and isinstance(node.value.args[0], ast.Name)
            and node.value.args[0].id == "refresh_resolution_labels"
        )
        self.assertEqual(
            [item.id for item in binding.args[1].elts],
            ["model_family", "base_model", "aspect_ratios_selection"],
        )
        self.assertEqual([item.id for item in binding.args[2].elts], ["aspect_ratios_selection"])


if __name__ == "__main__":
    unittest.main()
