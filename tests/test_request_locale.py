"""Toasts and errors are translated on the server for the requesting browser."""

from types import SimpleNamespace
import unittest

from gradio.context import LocalContext

from ruinedfooocus.core.translation_manager import localize, request_locale, resolve_locale


class RequestLocaleTests(unittest.TestCase):
    def test_regional_fallbacks_and_language_priorities(self):
        for header, expected in (
            ("zh-Hant-HK, en;q=0.8", "zh-TW"),
            ("zh-SG", "zh-CN"),
            ("pt-PT", "pt-BR"),
            ("de;q=0, es;q=0.5, fr;q=0.9", "fr"),
            ("unsupported, en", "en"),
        ):
            with self.subTest(header=header):
                request = SimpleNamespace(
                    cookies={"rf_ui_locale": "ja"}, headers={"accept-language": header}
                )
                self.assertEqual(resolve_locale(request=request), "ja")
                self.assertEqual(resolve_locale("auto", request=request), expected)

    def test_current_request_language_is_used_and_english_is_the_fallback(self):
        self.assertEqual(request_locale(), "en")
        request = SimpleNamespace(cookies={}, headers={"accept-language": "de-DE,de;q=0.9"})
        token = LocalContext.request.set(request)
        try:
            self.assertEqual(request_locale(), "de")
            message = localize(
                "Replaced the saved size with the same name: {name}",
                request_locale(),
                name="Poster",
            )
        finally:
            LocalContext.request.reset(token)
        self.assertTrue(message.endswith(": Poster"))
        self.assertNotIn("__i18n__", message)
        self.assertNotIn("Replaced the saved size", message)


if __name__ == "__main__":
    unittest.main()
