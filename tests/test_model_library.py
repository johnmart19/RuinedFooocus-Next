"""Settings > Model Library: links, statuses, and the reversible cleanup."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.features.models import model_library as library


def item(name, kind, family=None, path=None, **extra):
    return {
        "path": str(path or f"/m/{name}"),
        "name": name,
        "label": name,
        "kind": kind,
        "media": "images",
        "family": family,
        "bytes": 10,
        "status": "ready",
        "reasons": [],
        "missing": [],
        "uses": [],
        "used_by": [],
        **extra,
    }


class LinkTests(unittest.TestCase):
    def link(self, items, parts, retired=False):
        # Whether a family is retired comes from the installed ComfyUI templates,
        # which other tests load: pinned here so the order of tests can't change it.
        with (
            patch.object(library, "_template_parts", side_effect=lambda path: parts[path]),
            patch.object(library, "_training_family", return_value=None),
            patch.object(library, "_missing_components", return_value=None),
            patch.object(library, "_family_retired", return_value=retired),
        ):
            library._link(items)
        return {row["name"]: row for row in items}

    def test_statuses_and_links_in_both_directions(self):
        rows = self.link(
            [
                item("wai.safetensors", "checkpoints", "SDXL"),
                item("anima.safetensors", "checkpoints", "Anima"),
                item("krea.safetensors", "checkpoints", "Krea2"),
                item("vae.safetensors", "vae"),
                item("te.safetensors", "text_encoders"),
                item("pony_lora.safetensors", "loras", "Pony"),
                item("sd15_hn.pt", "hypernetworks", "SD 1.5"),
                item("custom_vae.safetensors", "vae"),
            ],
            {
                "/m/wai.safetensors": ([], []),
                "/m/anima.safetensors": (["vae.safetensors", "te.safetensors"], []),
                "/m/krea.safetensors": (
                    ["vae.safetensors", "qwen3vl.safetensors"],
                    [{"name": "qwen3vl.safetensors", "folder": "clip", "bytes": 5}],
                ),
            },
        )
        self.assertEqual(rows["vae.safetensors"]["status"], "shared")
        self.assertEqual(
            sorted(rows["vae.safetensors"]["used_by"]), ["anima.safetensors", "krea.safetensors"]
        )
        self.assertEqual(rows["te.safetensors"]["status"], "ready")
        self.assertEqual(rows["krea.safetensors"]["status"], "missing_parts")
        self.assertEqual(rows["krea.safetensors"]["missing"][0]["name"], "qwen3vl.safetensors")
        # A Pony LoRA runs on an installed SDXL model (same architecture).
        self.assertEqual(rows["pony_lora.safetensors"]["compatible"], ["wai.safetensors"])
        # A hypernetwork needs an SD 1.x model, and none is installed: kept, not "disposable".
        self.assertEqual(rows["sd15_hn.pt"]["status"], "needs_base")
        self.assertTrue(rows["sd15_hn.pt"]["reasons"])
        # A part no model loads by name is still ready (chosen in Components).
        self.assertEqual(rows["custom_vae.safetensors"]["status"], "ready")

    def test_a_part_chosen_in_components_is_not_missing(self):
        with (
            patch.object(
                library,
                "_template_parts",
                return_value=(["vae.safetensors"], [{"name": "te.safetensors"}]),
            ),
            patch.object(library, "_training_family", return_value=None),
            patch.object(library, "_missing_components", return_value=[]),
        ):
            items = [item("krea.safetensors", "checkpoints", "Krea2")]
            library._link(items)
        self.assertEqual(items[0]["status"], "ready")
        self.assertEqual(items[0]["missing"], [])

    def test_an_adapter_for_a_family_rf_does_not_run_is_unsupported(self):
        rows = self.link([item("old_hn.pt", "hypernetworks", "SD 1.5")], {}, retired=True)
        self.assertEqual(rows["old_hn.pt"]["status"], "unsupported")
        self.assertIn("no workflow", rows["old_hn.pt"]["reasons"][0])

    def test_an_adapter_whose_only_model_lacks_parts_is_not_ready(self):
        rows = self.link(
            [
                item("moss.safetensors", "checkpoints", "MOSSImage"),
                item("moss_lora.safetensors", "loras", "MOSS Image"),
            ],
            {"/m/moss.safetensors": ([], [{"name": "qwen3.5_9b.safetensors"}])},
        )
        self.assertEqual(rows["moss.safetensors"]["status"], "missing_parts")
        self.assertEqual(rows["moss_lora.safetensors"]["status"], "needs_base")
        self.assertIn("moss.safetensors", rows["moss_lora.safetensors"]["reasons"][0])

    def test_identical_files_are_possible_duplicates(self):
        rows = self.link(
            [
                item("a.safetensors", "loras", "SDXL", sha256="x"),
                item("b.safetensors", "loras", "SDXL", sha256="x"),
                item("c.safetensors", "checkpoints", "SDXL"),
            ],
            {"/m/c.safetensors": ([], [])},
        )
        self.assertEqual(rows["a.safetensors"]["status"], "duplicate")
        self.assertEqual(rows["a.safetensors"]["duplicates"], ["/m/b.safetensors"])


class CleanupTests(unittest.TestCase):
    """Only disposable files in a temporary folder are moved here."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.models = self.root / "models" / "loras"
        self.models.mkdir(parents=True)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.manager = SimpleNamespace(
            model_paths={"cache_path": str(self.cache)},
            paths={"path_loras": [str(self.models)]},
            get_abspath=Path,
        )
        self.free = self.models / "free.safetensors"
        self.free.write_bytes(b"x" * 10)
        self.used = self.models / "shared_vae.safetensors"
        self.used.write_bytes(b"y" * 10)
        scan = {
            "items": [
                item("free.safetensors", "loras", "SDXL", path=self.free),
                item(
                    "shared_vae.safetensors",
                    "vae",
                    path=self.used,
                    used_by=["anima.safetensors"],
                ),
            ]
        }
        (self.cache / library.LIBRARY_FILE).write_text(json.dumps(scan), encoding="utf-8")
        patches = [
            patch.object(library, "_quarantine_root", return_value=self.root / "quarantine"),
            patch.object(library, "_active_destinations", return_value=set()),
        ]
        for one in patches:
            one.start()
            self.addCleanup(one.stop)

    def test_preview_protects_used_and_outside_files(self):
        outside = self.root / "elsewhere.safetensors"
        outside.write_bytes(b"z")
        preview = library.preview_cleanup(
            self.manager, [str(self.free), str(self.used), str(outside)]
        )
        rows = {Path(row["path"]).name: row for row in preview["rows"]}
        self.assertEqual(rows["free.safetensors"]["blocked"], [])
        self.assertIn("Used by anima.safetensors", rows["shared_vae.safetensors"]["blocked"])
        self.assertTrue(rows["elsewhere.safetensors"]["blocked"])
        self.assertEqual(preview["reclaimable_bytes"], 10)
        # A preview moves nothing.
        self.assertTrue(self.free.exists())

    def test_deleting_removes_the_file_at_once_and_only_what_is_free(self):
        result = library.delete(self.manager, [str(self.free), str(self.used)])
        self.assertEqual([Path(row["from"]).name for row in result["deleted"]], [self.free.name])
        self.assertFalse(self.free.exists())
        self.assertTrue(self.used.exists())  # Another model needs it.
        self.assertEqual(library.quarantined(self.manager), [])

    def test_what_was_set_aside_can_be_deleted_for_good(self):
        batch = library.quarantine(self.manager, [str(self.free)])["batch"]
        stranger = self.root / "stranger.safetensors"
        stranger.write_bytes(b"mine")
        manifest = self.root / "quarantine" / batch / "manifest.json"
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        rows.append({"from": "x", "to": str(stranger), "bytes": 4})
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        result = library.delete_batch(self.manager, batch)
        self.assertEqual(len(result["deleted"]), 1)
        self.assertTrue(stranger.exists())  # Not in the batch's own folder.
        self.assertEqual(list((self.root / "quarantine").iterdir()), [])

    def test_only_a_batch_name_is_accepted(self):
        for name in ("", ".", "..", "../models", "20261224-020059/..", "loras"):
            with self.subTest(name), self.assertRaises(ValueError):
                library.delete_batch(self.manager, name)
            with self.subTest(name), self.assertRaises(ValueError):
                library.restore(self.manager, name)

    def test_quarantine_then_restore_puts_the_file_back(self):
        result = library.quarantine(self.manager, [str(self.free), str(self.used)])
        self.assertFalse(self.free.exists())
        self.assertTrue(self.used.exists())  # Blocked: still used.
        (batch,) = library.quarantined(self.manager)
        self.assertEqual(batch["bytes"], 10)
        restored = library.restore(self.manager, result["batch"])
        self.assertEqual(len(restored["restored"]), 1)
        self.assertEqual(self.free.read_bytes(), b"x" * 10)
        self.assertEqual(library.quarantined(self.manager), [])
        self.assertEqual(list((self.root / "quarantine").iterdir()), [])

    def test_restore_never_overwrites_a_new_file(self):
        result = library.quarantine(self.manager, [str(self.free)])
        self.free.write_bytes(b"new")
        restored = library.restore(self.manager, result["batch"])
        self.assertEqual(restored["restored"], [])
        self.assertEqual(self.free.read_bytes(), b"new")
        self.assertEqual(len(restored["kept"]), 1)

    def test_a_file_changed_since_the_scan_is_not_moved(self):
        self.free.write_bytes(b"x" * 99)
        preview = library.preview_cleanup(self.manager, [str(self.free)])
        self.assertIn("scan again", preview["rows"][0]["blocked"][0])


class OutdatedTests(unittest.TestCase):
    def test_a_new_file_or_a_new_start_asks_for_a_scan(self):
        folder = Path(tempfile.mkdtemp())
        os.utime(folder, (1000, 1000))
        roots = [{"setting": "loras", "path": str(folder)}]
        with (
            patch.object(library, "_roots", return_value=roots),
            patch.object(library, "STARTED", 1500),
        ):
            self.assertTrue(library.outdated(None, None))
            self.assertTrue(library.outdated(None, {"scanned": 1400}))
            self.assertFalse(library.outdated(None, {"scanned": 2000}))
            (folder / "new.safetensors").write_bytes(b"x")
            self.assertTrue(library.outdated(None, {"scanned": 2000}))


class ScanControlTests(unittest.TestCase):
    def test_stop_during_listing_keeps_the_last_result(self):
        manager = SimpleNamespace(model_paths={"cache_path": tempfile.mkdtemp()})

        def slow_listing():
            library.cancel()  # Pressed while the folders are listed.
            return [{"name": "a.safetensors", "path": "/m/a.safetensors"}]

        with (
            patch("ruinedfooocus.server.routes.models.installed_items", slow_listing),
            patch.object(library, "_autodetect_files", return_value=[]),
        ):
            with library._LOCK:
                library._STATE.update(running=True, cancel=False)
            try:
                self.assertIsNone(library.scan(manager))
            finally:
                with library._LOCK:
                    library._STATE.update(running=False, cancel=False)


if __name__ == "__main__":
    unittest.main()
