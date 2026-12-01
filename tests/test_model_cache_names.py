"""Models with the same file name in different subfolders keep separate caches."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ruinedfooocus.core.model_cache import (
    adopt_legacy_record,
    cache_file,
    cache_key,
    model_cache_file,
    relative_name,
)

ROOT = Path(__file__).resolve().parents[1]


class CacheKeyTests(unittest.TestCase):
    def test_root_level_names_are_unchanged_and_subfolders_are_kept(self):
        self.assertEqual(cache_key("style.safetensors"), Path("style.safetensors"))
        self.assertEqual(cache_key("sdxl/style.safetensors"), Path("sdxl/style.safetensors"))
        self.assertEqual(cache_key("sdxl\\style.safetensors"), Path("sdxl/style.safetensors"))

    def test_a_name_never_leaves_the_cache_folder(self):
        self.assertEqual(cache_key("../../escape.safetensors"), Path("escape.safetensors"))
        self.assertEqual(cache_key("C:/models/x.safetensors"), Path("x.safetensors"))
        self.assertEqual(cache_key("/abs/x.safetensors"), Path("x.safetensors"))

    def test_a_path_is_named_within_its_model_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "loras"
            path = root / "sdxl" / "style.safetensors"
            self.assertEqual(relative_name(path, [root]), "sdxl/style.safetensors")
            self.assertEqual(relative_name(path, [Path(folder) / "other"]), "style.safetensors")
            self.assertEqual(relative_name("sdxl\\style.safetensors", []), "sdxl/style.safetensors")


class SameNameTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.folder / "loras"
        self.cache = self.folder / "cache" / "loras"
        self.cache.mkdir(parents=True)
        self.models = SimpleNamespace(
            cache_paths={"loras": self.cache}, model_dirs={"loras": [self.root]}
        )
        self.first = self.root / "sdxl" / "style.safetensors"
        self.second = self.root / "sd15" / "style.safetensors"
        for path, size in ((self.first, 10), (self.second, 20)):
            path.parent.mkdir(parents=True)
            path.write_bytes(b"x" * size)

    def test_two_models_with_one_name_get_their_own_records(self):
        first = model_cache_file(self.models, "loras", self.first)
        second = model_cache_file(self.models, "loras", self.second)
        self.assertNotEqual(first, second)
        self.assertEqual(first, self.cache / "sdxl" / "style.safetensors")
        top = self.root / "plain.safetensors"
        self.assertEqual(
            model_cache_file(self.models, "loras", top), self.cache / "plain.safetensors"
        )

    def test_the_old_flat_record_moves_only_to_the_model_it_describes(self):
        from ruinedfooocus.features.models.model_identity import file_signature

        legacy = self.cache / "style"
        signature = file_signature(self.first)
        legacy.with_suffix(".json").write_text(
            json.dumps({"_rf_file_signature": signature, "trainedWords": ["tok"]}), "utf-8"
        )
        legacy.with_suffix(".jpeg").write_bytes(b"preview")
        legacy.with_suffix(".txt").write_text("tok", encoding="utf-8")
        # The other same-named model does not inherit the first one's record.
        other = model_cache_file(self.models, "loras", self.second, source=self.second)
        self.assertFalse(other.with_suffix(".json").exists())
        own = model_cache_file(self.models, "loras", self.first, source=self.first)
        self.assertEqual(
            json.loads(own.with_suffix(".json").read_text("utf-8"))["trainedWords"], ["tok"]
        )
        self.assertEqual(own.with_suffix(".jpeg").read_bytes(), b"preview")
        self.assertEqual(own.with_suffix(".txt").read_text(encoding="utf-8"), "tok")
        # An existing own record is never replaced by the flat one.
        own.with_suffix(".json").write_text("{}", encoding="utf-8")
        adopt_legacy_record(self.cache, "sdxl/style.safetensors", signature)
        self.assertEqual(own.with_suffix(".json").read_text(encoding="utf-8"), "{}")
        self.assertEqual(cache_file(self.cache, "sdxl/style.safetensors"), own)


class CallerTests(unittest.TestCase):
    def test_every_cache_lookup_uses_the_model_folder_name(self):
        for path in (
            "ruinedfooocus/features/models/model_handler.py",
            "ruinedfooocus/features/models/ui_checkpoint_tools.py",
            "ruinedfooocus/features/models/ui_model_components.py",
            "ruinedfooocus/core/util.py",
        ):
            text = (ROOT / path).read_text(encoding="utf-8")
            self.assertNotIn("/ path.name", text, path)
            self.assertNotIn("/ Path(model).name", text, path)
            self.assertNotIn("/ Path(lora).name", text, path)
        cards = (ROOT / "ruinedfooocus/features/models/resource_cards.py").read_text("utf-8")
        preview = cards[cards.index("def resource_preview(") :]
        preview = preview[: preview.index("def resource_card(")]
        # A flat preview may belong to a same-named model; it is not a candidate.
        self.assertNotIn("directory / path.name", preview)


class ScanTests(unittest.TestCase):
    def test_the_local_scan_moves_records_offline_too(self):
        handler = (ROOT / "ruinedfooocus/features/models/model_handler.py").read_text("utf-8")
        scan = handler[handler.index("    def update_all_models(self):") :]
        scan = scan[: scan.index("    def start_metadata_updates(self):")]
        self.assertIn("self._adopt_subfolder_caches(model_type, names)", scan)

    def test_the_models_page_shows_a_subfolder_models_own_preview(self):
        from PIL import Image

        from ruinedfooocus.features.models.ui_acquisition import cached_preview

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            loras, cache = folder / "loras", folder / "cache"
            own = loras / "sdxl" / "style.safetensors"
            other = loras / "sd15" / "style.safetensors"
            for path in (own, other):
                path.parent.mkdir(parents=True)
                path.write_bytes(b"x")
            (cache / "loras" / "sdxl").mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(cache / "loras" / "sdxl" / "style.jpeg")
            Image.new("RGB", (8, 8)).save(cache / "loras" / "style.jpeg")
            manager = SimpleNamespace(
                DOWNLOADABLE_FILES={},
                model_paths={"cache_path": cache},
                get_model_folders=lambda category: [loras],
            )

            def row(path):
                return dict(
                    key=str(path),
                    local=str(path),
                    destination=str(path),
                    category="loras",
                    _ambiguous_preview_cache=True,
                )

            self.assertEqual(
                Path(cached_preview(row(own), manager, cache)),
                cache / "loras" / "sdxl" / "style.jpeg",
            )
            # The flat preview may be another model's: none rather than the wrong one.
            self.assertIsNone(cached_preview(row(other), manager, cache))


if __name__ == "__main__":
    unittest.main()
