"""ComfyUI template source of the Models download browser."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.features.models import comfy_template_catalogue as catalogue
from ruinedfooocus.features.models import popular_models as feed

URL = "https://huggingface.co/org/repo/resolve/main/split_files/{}"


def template(*models):
    return {
        "nodes": [
            {
                "type": "UNETLoader",
                "properties": {
                    "models": [
                        dict(name=name, url=URL.format(name), directory=directory)
                        for name, directory in models
                    ]
                },
            }
        ],
        "definitions": {"subgraphs": []},
    }


class Templates:
    def __init__(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        documents = {
            "image_a": template(
                ("a.safetensors", "diffusion_models"), ("te.safetensors", "text_encoders")
            ),
            "image_b": template(("b.safetensors", "checkpoints")),
            "image_unknown_folder": template(("c.safetensors", "audio_encoders")),
            "image_tool": template(("up.pth", "upscale_models")),
        }
        for name, document in documents.items():
            (self.root / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
        entry = dict(mediaType="image", openSource=True, tags=["Text to Image"])
        index = [
            {
                "title": "Image",
                "templates": [
                    dict(
                        entry,
                        name="image_a",
                        title="A",
                        models=["Fam A"],
                        usage=5,
                        date="2026-01-01",
                        size=10,
                    ),
                    dict(
                        entry,
                        name="image_b",
                        title="B",
                        models=["Fam B"],
                        usage=9,
                        date="2026-03-01",
                    ),
                    dict(
                        entry,
                        name="image_unknown_folder",
                        title="C",
                        models=[],
                        usage=1,
                        date="2026-02-01",
                    ),
                    dict(
                        entry,
                        name="image_closed",
                        title="D",
                        openSource=False,
                        models=[],
                        usage=1,
                        date="",
                    ),
                ],
            },
            {
                "title": "Image Tools",
                "templates": [
                    dict(entry, name="image_tool", title="Up", models=["Up"], usage=1, date="")
                ],
            },
            {
                "title": "Video",
                "templates": [dict(entry, name="video_x", title="V", models=[], usage=99, date="")],
            },
        ]
        (self.root / "index.json").write_text(json.dumps(index), encoding="utf-8")

    def __enter__(self):
        catalogue._entries.cache_clear()
        self.patch = patch.object(catalogue, "templates_root", return_value=self.root)
        self.patch.start()
        return self

    def __exit__(self, *exc):
        self.patch.stop()
        catalogue._entries.cache_clear()
        self.temporary.cleanup()


class Manager:
    def __init__(self, root):
        self.root = Path(root)

    def get_model_folders(self, folder):
        return [self.root / folder]

    def get_model_download_folder(self, folder):
        return self.root / folder


class ComfyTemplateCatalogueTests(unittest.TestCase):
    def test_entries_come_from_the_index_with_their_files(self):
        with Templates():
            rows = catalogue.entries("Image templates")
            self.assertEqual([row["template"] for row in rows], ["image_b", "image_a"])
            a = rows[1]
            self.assertEqual(
                (a["name"], a["base"], a["downloads"], a["bytes"]), ("A", "Fam A", 5, 10)
            )
            self.assertEqual(
                [(f["name"], f["folder"], f["repository"], f["path"]) for f in a["files"]],
                [
                    ("a.safetensors", "diffusion_models", "org/repo", "split_files/a.safetensors"),
                    ("te.safetensors", "clip", "org/repo", "split_files/te.safetensors"),
                ],
            )
            # A file in a folder RF does not have, or a closed template, is not offered.
            self.assertNotIn("image_unknown_folder", [row["template"] for row in rows])
            self.assertEqual(
                [row["template"] for row in catalogue.entries("Image tool templates")],
                ["image_tool"],
            )
            self.assertEqual(
                [row["template"] for row in catalogue.entries("Image templates", "Name")],
                ["image_a", "image_b"],
            )
            self.assertEqual(catalogue.entries("Video"), [])

    def test_feed_reads_templates_without_a_cache_or_request(self):
        with Templates(), tempfile.TemporaryDirectory() as cache:
            result = feed.load(
                "ComfyUI",
                "Image templates",
                "Newest",
                cache_dir=cache,
                fetch_items=lambda *a: self.fail("no request"),
                is_offline=lambda: True,
            )
            self.assertEqual([row["template"] for row in result["entries"]], ["image_b", "image_a"])
            self.assertFalse(result["stale"])
            self.assertEqual(result["error"], "")
            self.assertEqual(list(Path(cache).rglob("*")), [])
            self.assertEqual(
                feed.peek("ComfyUI", "Image templates", "Newest", cache_dir=cache)["entries"],
                result["entries"],
            )
            target = feed.thumbnail_path(result["entries"][0], cache)
            self.assertIn("catalogue-previews", target.parts)

    def test_installed_when_every_file_is_present(self):
        with Templates(), tempfile.TemporaryDirectory() as models:
            manager = Manager(models)
            entry = catalogue.entries("Image templates", "Name")[0]
            self.assertFalse(catalogue.is_installed(entry, manager))
            (Path(models) / "diffusion_models").mkdir()
            (Path(models) / "diffusion_models" / "a.safetensors").write_bytes(b"x")
            self.assertEqual(
                [item["name"] for item in catalogue.missing_files(entry, manager)],
                ["te.safetensors"],
            )
            (Path(models) / "clip").mkdir()
            (Path(models) / "clip" / "te.safetensors").write_bytes(b"x")
            self.assertTrue(catalogue.is_installed(entry, manager))

    def test_download_is_pinned_and_verified_from_hugging_face(self):
        digest = "ab" * 32
        commit = "c" * 40
        metadata = lambda url: SimpleNamespace(etag=f'"{digest}"', commit_hash=commit, size=123)
        submitted = []
        service = SimpleNamespace(
            submit=lambda request, progress=None: submitted.append(request) or "job"
        )
        with Templates(), tempfile.TemporaryDirectory() as models:
            item = catalogue.entries("Image templates", "Name")[0]["files"][0]
            destination, job = catalogue.start_download(
                item, Manager(models), service=service, metadata=metadata
            )
            self.assertEqual(job, "job")
            request = submitted[0]
            self.assertEqual(
                request.url,
                f"https://huggingface.co/org/repo/resolve/{commit}/split_files/a.safetensors",
            )
            self.assertEqual((request.sha256, request.expected_size), (digest, 123))
            self.assertEqual(destination, Path(models) / "diffusion_models" / "a.safetensors")
            # A file Hugging Face gives no SHA256 for is refused.
            git_file = lambda url: SimpleNamespace(
                etag='"' + "d" * 40 + '"', commit_hash=commit, size=5
            )
            with self.assertRaisesRegex(ValueError, "no SHA256"):
                catalogue.resolve(item, metadata=git_file)
            # A file already in a model folder is not fetched again.
            destination.write_bytes(b"x")
            self.assertEqual(
                catalogue.start_download(item, Manager(models), service=service)[1], None
            )


if __name__ == "__main__":
    unittest.main()
