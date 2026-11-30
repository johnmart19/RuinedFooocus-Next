"""Toasts and errors are translated on the server for the requesting browser."""

from types import SimpleNamespace
import unittest

from gradio.context import LocalContext

from ruinedfooocus.core.translation_manager import localize, request_locale


class RequestLocaleTests(unittest.TestCase):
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
