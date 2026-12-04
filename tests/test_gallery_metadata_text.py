import json
import unittest

from ruinedfooocus.features.gallery.imagebrowser import format_metadata_string


class GalleryMetadataText(unittest.TestCase):
    def text(self, **params):
        return format_metadata_string(
            {"file_path": "out.png", "parameters": json.dumps({"Prompt": "cat", **params})}
        )

    def test_empty_optional_rows_are_omitted(self):
        text = self.text(base_model_name="model.safetensors", base_model_hash="", software="")
        self.assertIn("Model: model.safetensors", text)
        self.assertNotIn("Hash:", text)
        self.assertNotIn("Software", text)

    def test_recorded_hash_is_shown(self):
        text = self.text(base_model_name="model.safetensors", base_model_hash="abc123")
        self.assertIn("Hash: abc123", text)

    def test_localized_metadata_keeps_prompt_filename_and_backend_tokens(self):
        text = format_metadata_string(
            {
                "file_path": "outputs/Width Software.png",
                "width": 640,
                "parameters": json.dumps(
                    {"Prompt": "Width Software", "sampler_name": "euler_ancestral"}
                ),
            },
            locale="ru",
        )
        self.assertIn("Файл: outputs/Width Software.png", text)
        self.assertIn("\nWidth Software\n", text)
        self.assertIn("Настройки генерации:", text)
        self.assertIn("Ширина: 640", text)
        self.assertIn("Сэмплер: euler_ancestral", text)


if __name__ == "__main__":
    unittest.main()
