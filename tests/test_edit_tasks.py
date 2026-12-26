"""Which installed models the Editor's simple start suggests."""

import unittest

from ruinedfooocus.features.image_editing.edit_tasks import is_base, suggested_models


class SuggestedModelTests(unittest.TestCase):
    def test_a_base_model_is_not_the_quick_one(self):
        base, quick = "flux-2-klein-base-4b.safetensors", "flux-2-klein-9b-kv.safetensors"
        kind = "Flux2, instruction edit"
        self.assertEqual(suggested_models([(base, kind), (quick, kind)])["quick"], quick)
        # Alone it still does the work.
        self.assertEqual(suggested_models([(base, kind)])["quick"], base)

    def test_base_is_a_word_of_its_own(self):
        self.assertTrue(is_base("Klein-4B-Base_fp8.safetensors"))
        self.assertFalse(is_base("database-turbo.safetensors"))

    def test_a_style_borrower_is_never_suggested(self):
        found = suggested_models([("krea2.safetensors", "Krea2, style reference")])
        self.assertEqual(found, {"quick": None, "best": None})


if __name__ == "__main__":
    unittest.main()
