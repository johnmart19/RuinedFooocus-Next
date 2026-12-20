"""A downloaded model brings the parts its workflow loads."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


FILES = [
    {"name": "model.safetensors", "folder": "diffusion_models"},
    {"name": "te.safetensors", "folder": "text_encoders"},
    {"name": "vae.safetensors", "folder": "vae"},
    {"name": "turbo-lora.safetensors", "folder": "loras"},
]


def prompt(*names):
    return {
        str(i): {"class_type": "Loader", "inputs": {"name": name}} for i, name in enumerate(names)
    }


class CompanionFileTests(unittest.TestCase):
    def run_companions(self, *, composed=None, installed=(), loaded=None):
        from ruinedfooocus.features.generation import comfy_templates as ct
        from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

        compose = (
            (lambda *args, **kwargs: (composed, None))
            if composed is not None
            else (lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("needs input media")))
        )
        with (
            patch.object(
                ct, "_resolve", return_value=Path("D:/m/diffusion_models/mine.safetensors")
            ),
            patch.object(ct, "template_for", return_value="image_x"),
            patch.object(catalogue, "required_files", return_value=FILES),
            patch.object(ct, "compose", side_effect=compose),
            patch.object(ct, "_loaded_files", return_value=loaded),
            patch.object(
                catalogue,
                "installed_file",
                side_effect=lambda item, manager: (
                    Path(item["name"]) if item["name"] in installed else None
                ),
            ),
            patch(
                "ruinedfooocus.backends.comfy.template_classes.load",
                return_value={"image_x": {"file": "model.safetensors"}},
            ),
        ):
            return [
                item["name"] for item in ct.companion_files("mine.safetensors", SimpleNamespace())
            ]

    def test_only_the_parts_the_graph_uses_and_are_missing(self):
        # The graph a prompt-only run builds: this model, its text encoder and VAE;
        # the template's optional Turbo LoRA is off, so it is not fetched.
        names = self.run_companions(
            composed=prompt("mine.safetensors", "te.safetensors", "vae.safetensors"),
            installed={"te.safetensors"},
        )
        self.assertEqual(names, ["vae.safetensors"])

    def test_media_templates_use_the_files_the_graph_loads(self):
        # Composing needs input media: the pruned graph's files, without the
        # template's own main model (the downloaded file replaces it).
        names = self.run_companions(
            loaded={"model.safetensors", "te.safetensors", "vae.safetensors"}
        )
        self.assertEqual(names, ["te.safetensors", "vae.safetensors"])


class QueueCompanionTests(unittest.TestCase):
    def test_only_model_folders_queue_parts_and_never_offline(self):
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.server.routes import models as route

        queued = []
        part = {"name": "vae.safetensors", "folder": "vae"}
        with (
            patch.object(shared, "models", SimpleNamespace(offline=False), create=True),
            patch.object(shared, "path_manager", SimpleNamespace(), create=True),
            patch(
                "ruinedfooocus.features.generation.comfy_templates.companion_files",
                return_value=[part],
            ),
            patch.object(
                route,
                "_queue_template_file",
                side_effect=lambda item, m: queued.append(item) or "id",
            ),
        ):
            self.assertEqual(
                route._queue_companions(Path("D:/m/images/diffusion_models/x.safetensors")), ["id"]
            )
            self.assertEqual(route._queue_companions(Path("D:/m/images/loras/x.safetensors")), [])
            shared.models.offline = True
            self.assertEqual(
                route._queue_companions(Path("D:/m/images/checkpoints/x.safetensors")), []
            )
        self.assertEqual(queued, [part])


if __name__ == "__main__":
    unittest.main()
