"""Civitai's list: words are searched on the site, and "Made for" finds a model's files."""

import unittest
from unittest import mock

from ruinedfooocus.features.models import popular_models as popular


def model(name, base, downloads=0, published="2026-12-01"):
    return {
        "name": name,
        "type": "LORA",
        "stats": {"downloadCount": downloads, "thumbsUpCount": 0},
        "modelVersions": [
            {
                "id": abs(hash((name, value))) % 10**6,
                "name": "v1",
                "baseModel": value,
                "availability": "Public",
                "publishedAt": f"{published}T00:00:00Z",
                "images": [],
                "files": [
                    {
                        "name": f"{name}.safetensors",
                        "type": "Model",
                        "primary": True,
                        "sizeKB": 1000,
                        "metadata": {"format": "SafeTensor"},
                        "hashes": {"SHA256": "a" * 64},
                        "downloadUrl": "https://civitai.com/api/download/models/1",
                    }
                ],
            }
            for value in ([base] if isinstance(base, str) else base)
        ],
    }


class CivitaiSearchTests(unittest.TestCase):
    def setUp(self):
        popular._searches.clear()
        self.addCleanup(popular._searches.clear)

    def search(self, items, sort="Most downloaded", **values):
        with (
            mock.patch.object(popular, "_get_json", return_value={"items": items}) as asked,
            mock.patch.object(popular, "base_models_for", return_value=["Flux.2 Klein 9B"]),
        ):
            for _ in range(2):  # The second is answered from memory.
                found = popular.load(
                    "Civitai",
                    "LoRAs",
                    sort,
                    "This week",
                    cache_dir="unused",
                    is_offline=lambda: False,
                    text="Red scarf",
                    **values,
                )
        asked.assert_called_once()
        return [entry["name"] for entry in found["entries"]], asked.call_args.args[1]

    def test_the_words_go_to_civitai_and_cover_all_time(self):
        names, asked = self.search([model("a", "Anima", 5), model("b", "Anima", 90)])
        self.assertEqual((asked["query"], asked["period"]), ("Red scarf", "AllTime"))
        self.assertEqual(names, ["b", "a"])

    def test_results_are_in_the_chosen_order(self):
        items = [model("old", "Anima", 9, "2026-01-01"), model("new", "Anima", 1, "2026-12-01")]
        self.assertEqual(self.search(items, "Newest")[0], ["new", "old"])

    def test_a_name_with_the_words_comes_before_a_mention(self):
        items = [model("Popular set", "Anima", 900), model("Scarf, red", "Anima", 1)]
        self.assertEqual(self.search(items)[0], ["Scarf, red", "Popular set"])

    def test_a_model_with_versions_for_several_models_shows_the_wanted_one(self):
        items = [model("both", ["Anima", "Flux.2 Klein 9B"]), model("other", "Anima")]
        self.assertEqual(self.search(items, base="Flux2")[0], ["both"])

    def test_made_for_knows_civitais_names_for_an_installed_model(self):
        for name, wanted in (
            ("Flux.2 Klein 9B", "Flux2"),
            ("Flux.2 D", "Flux2"),
            ("Ideogram 4.6", "Ideogram46"),
            ("Anima Turbo", "Anima"),
        ):
            with self.subTest(name):
                self.assertTrue(popular.made_for(popular.supported_family(name), wanted))
        self.assertFalse(popular.made_for("Anima", "Flux2"))
        self.assertTrue(popular.made_for("WAN21_T2V", "media:video"))


if __name__ == "__main__":
    unittest.main()
