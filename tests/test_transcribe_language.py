"""The language transcribing starts with."""

import unittest
from unittest.mock import patch

from ruinedfooocus.backends.audiocpp import models


class TranscribeLanguageTests(unittest.TestCase):
    def start(self, page, default, languages):
        spec = {"family": "x", "languages": languages, "options": {"request": []}}
        option = {"name": "language", "type": "string", "default": default}
        spec["options"]["request"].append(option)
        package = {"id": "x_q8", "tasks": ["asr"]}
        with (
            patch.object(models, "find_package", return_value=(spec, package)),
            patch.object(models, "package_tasks", return_value=["asr"]),
            patch.object(models, "default_task", return_value="asr"),
            patch("ruinedfooocus.core.translation_manager.request_locale", return_value=page),
        ):
            found = models.model_settings("x_q8")["options"]
        return next(item["default"] for item in found if item["name"] == "language")

    def test_a_model_that_finds_it_does_so_and_others_start_on_the_pages(self):
        self.assertEqual(self.start("ru", "auto", ["en", "ru"]), "auto")
        self.assertEqual(self.start("ru", "en", ["en", "ru"]), "ru")
        self.assertEqual(self.start("pt-BR", "en", ["en", "pt"]), "pt")
        self.assertEqual(self.start("uk", "en", ["en", "ru"]), "en")


if __name__ == "__main__":
    unittest.main()
