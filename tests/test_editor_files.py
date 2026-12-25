"""What the Editor writes: saved results keep their settings, and old working files go."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from ruinedfooocus.features.gallery.editor_session import EditorSessionStore
from ruinedfooocus.features.gallery.imagebrowser import get_png_metadata

OWNER = ("test",)


class EditorFilesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.store = EditorSessionStore(self.root / "editor-sessions")
        self.store.root.mkdir()

    def picture(self, path, parameters=None, size=(16, 8)):
        info = PngInfo()
        if parameters:
            info.add_text("parameters", parameters)
        Image.new("RGBA", size).save(path, pnginfo=info)
        return path

    def paint(self, snap, size=(16, 8)):
        path = self.picture(self.store.root / f"paint-{uuid.uuid4().hex}.png", size=size)
        ticket = self.store.capture(
            snap.session_id, snap.revision, "paint", {}, source_id=snap.head_id, owner=OWNER
        )
        return path, self.store.complete(ticket, path, execution={"kind": "paint"}, owner=OWNER)

    def save(self, snap):
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.server.routes import editor

        outputs, listed = self.root / "outputs", []
        browser = SimpleNamespace(add_image=lambda *args, **_: listed.append(args[2]))
        with (
            patch.dict(shared.path_manager.model_paths, {"temp_outputs_path": outputs}),
            patch.dict(shared.shared_cache, {"browser": browser}),
            patch.object(editor, "current_request_owner", return_value=OWNER),
            patch.object(editor, "_session", return_value=(self.store, snap)),
        ):
            saved = editor.editor_save_to_gallery(snap.session_id, None)
        metadata = get_png_metadata(saved["path"])
        self.assertEqual(listed[0].get("parameters"), metadata.get("parameters"))
        return metadata

    def test_a_painted_result_keeps_the_settings_it_began_with(self):
        settings = {"Prompt": "a red fox", "seed": 5, "width": 64, "height": 64}
        source = self.picture(self.root / "in.png", json.dumps(settings))
        snap = self.store.start(source, owner=OWNER)
        for _ in range(2):
            _, snap = self.paint(snap)
        saved = json.loads(self.save(snap)["parameters"])
        self.assertEqual((saved["Prompt"], saved["seed"]), ("a red fox", 5))
        self.assertEqual((saved["width"], saved["height"]), (16, 8))

    def test_a_picture_without_settings_gets_none(self):
        snap = self.store.start(self.picture(self.root / "in.png"), owner=OWNER)
        _, snap = self.paint(snap)
        self.assertNotIn("parameters", self.save(snap))

    def test_an_opened_picture_brings_its_settings_into_the_session(self):
        from ruinedfooocus.server.routes import editor, media
        from ruinedfooocus.server.schemas import EditorSessionCreateRequest

        source = self.picture(self.root / "in.png", json.dumps({"Prompt": "a red fox"}))
        with (
            patch.object(editor, "current_request_owner", return_value=OWNER),
            patch.object(media, "_allowed_roots", return_value=[self.root]),
            patch(
                "ruinedfooocus.features.gallery.editor_session.default_store",
                return_value=self.store,
            ),
        ):
            made = editor.create_editor_session(
                EditorSessionCreateRequest(source="upload", path=str(source)), None
            )
        self.assertEqual(made["source_generation"]["prompt"], "a red fox")

    def test_only_old_working_files_that_no_session_names_are_deleted(self):
        source = self.picture(self.root / "in.png")
        kept, _ = self.paint(self.store.start(source, owner=OWNER))
        unused, new, other = (
            self.picture(self.store.root / name)
            for name in (
                f"mask-{uuid.uuid4().hex}.png",
                f"paint-{uuid.uuid4().hex}.png",
                "mine.png",
            )
        )
        for path in (kept, unused, other):
            os.utime(path, (1, 1))
        broken = self.store.root / f"{uuid.uuid4().hex}.json"
        broken.write_text("{", encoding="utf-8")
        self.store.start(source, owner=OWNER)
        self.assertTrue(unused.exists())  # The unreadable session may name it.
        broken.unlink()
        self.store.start(source, owner=OWNER)
        self.assertEqual(
            [path.exists() for path in (kept, unused, new, other)], [True, False, True, True]
        )


if __name__ == "__main__":
    unittest.main()
