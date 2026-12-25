"""Image models picked by name, and dropped files, come from ComfyUI's template package."""

from concurrent.futures import Future
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ruinedfooocus.backends.comfy import template_classes
from ruinedfooocus.features.generation import image_preparation
from ruinedfooocus.features.models import comfy_template_catalogue as catalogue
from ruinedfooocus.features.models.image_components import IMAGE_COMPONENTS
from ruinedfooocus.features.models.model_identity import template_source


def _template_main_file():
    """(file name, class) of an image template's main model in diffusion_models."""
    for row in template_classes.load().values():
        item = template_source(row.get("file"))
        if (
            item
            and item["folder"] == "diffusion_models"
            and item["media"] == "images"
            and item["native_class"] in IMAGE_COMPONENTS
        ):
            return item["name"], item["native_class"]
    return None


class _Manager:
    def __init__(self, root):
        self.root = Path(root)
        self.DOWNLOADABLE_FILES = {}
        self.model_paths = {}

    def get_model_folders(self, category):
        folder = self.root / category
        folder.mkdir(parents=True, exist_ok=True)
        return [folder]

    def download_destination(self, folder, filename, media=None):
        return self.get_model_folders(folder)[0] / filename


class _Service:
    def __init__(self):
        self.requests = []

    def submit(self, request, progress=None):
        self.requests.append(request)
        request.destination.write_bytes(b"weights")
        done = Future()
        done.set_result(None)
        return done

    @contextmanager
    def artifact_lease(self, path, cancelled=None, write=False):
        yield Path(path)


@unittest.skipIf(catalogue.templates_root() is None, "ComfyUI template package not installed")
class TemplateModelSourceTests(unittest.TestCase):
    def setUp(self):
        found = _template_main_file()
        if found is None:
            self.skipTest("No template main model in the installed template data")
        self.name, self.native_class = found
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.manager = _Manager(self.directory.name)

    def test_template_source_names_folder_url_and_class(self):
        item = template_source(self.name)
        self.assertEqual(item["folder"], "diffusion_models")
        self.assertTrue(item["url"].startswith("https://huggingface.co/"))
        self.assertEqual(item["native_class"], self.native_class)
        self.assertIsNone(template_source("not-a-template-file.safetensors"))

    def test_missing_template_model_is_captured_for_download(self):
        data = image_preparation.capture_pending_image_selection(
            {"base_model_name": self.name}, self.manager
        )
        pending = image_preparation.pending_image_selection(data)
        self.assertIsNotNone(pending)
        self.assertTrue(pending.catalogue_key.startswith(image_preparation.TEMPLATE_SOURCE))
        self.assertEqual(pending.native_family, self.native_class)
        self.assertEqual(
            pending.primary.request.destination,
            (self.manager.root / "diffusion_models" / self.name).resolve(),
        )

    def test_installed_template_model_needs_no_selection(self):
        (self.manager.get_model_folders("diffusion_models")[0] / self.name).write_bytes(b"x")
        data = {"base_model_name": self.name}
        self.assertIsNone(image_preparation.capture_pending_image_selection(data, self.manager))

    def test_preparation_pins_the_file_then_installs_it(self):
        # The CPU runner sets offline variables; this download is simulated.
        with mock.patch.dict(os.environ, {"RF_OFFLINE": "0", "HF_HUB_OFFLINE": "0"}):
            data = image_preparation.capture_pending_image_selection(
                {"base_model_name": self.name}, self.manager
            )
        pinned = dict(
            template_source(self.name),
            url="https://huggingface.co/org/repo/resolve/" + "a" * 40 + "/model.safetensors",
            sha256="b" * 64,
            bytes=7,
        )
        service = _Service()
        with (
            mock.patch.object(catalogue, "resolve", return_value=pinned),
            mock.patch.object(image_preparation, "_check_disk_capacity"),
            mock.patch.object(image_preparation, "_validate_primary_source") as validate,
        ):
            result = image_preparation.prepare_pending_image_selection(
                data, check_cancelled=lambda: None, service=service
            )
        (request,) = service.requests
        self.assertEqual((request.sha256, request.expected_size), ("b" * 64, 7))
        validate.assert_called_once()
        self.assertEqual(result["base_model_name"], str(request.destination))
        self.assertNotIn(image_preparation.PENDING_KEY, result)
        self.assertIsNotNone(result["_prepared_primary_asset"].signature)

    def test_a_workflow_of_rf_that_cuts_out_the_subject_lists_that_model(self):
        if catalogue.templates_root() is None:
            self.skipTest("needs ComfyUI's template data")
        names = {item["name"] for item in catalogue.required_files("rf_3d_hunyuan3d_v2_mini")}
        self.assertIn(catalogue.CUT_OUT_FILE, names)

    def test_dropped_file_is_sorted_by_its_template_folder(self):
        from ruinedfooocus.features.models.model_inbox import _template_category

        self.assertEqual(_template_category(Path("inbox") / self.name), "diffusion_models")
        self.assertIsNone(_template_category(Path("inbox/unknown.safetensors")))


if __name__ == "__main__":
    unittest.main()
