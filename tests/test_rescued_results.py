"""A finished result the output folder cannot take is kept somewhere else, and told."""

from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from ruinedfooocus.core import rescue


class RescueTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.full = [self.root / "wanted"]
        self.others = [self.root / "own", self.root / "account"]
        for one in (
            patch.object(rescue, "places", return_value=self.others),
            patch.object(rescue, "rescued", set()),
        ):
            one.start()
            self.addCleanup(one.stop)
        self.told = []

    def save(self, write, target, **options):
        def limited(path):
            if any(path.is_relative_to(drive) for drive in self.full):
                path.write_bytes(b"half")
                raise OSError(28, "No space left on device")
            write(path)

        return rescue.save(limited, target, tell=self.told.append, **options)

    def test_a_picture_goes_to_the_first_folder_that_takes_it(self):
        self.full.append(self.root / "own")
        target = self.root / "wanted" / "2026-12-25" / "fox.png"
        saved = self.save(Image.new("RGB", (8, 8), "red").save, target)
        self.assertEqual(saved, self.root / "account" / "fox.png")
        self.assertEqual(Image.open(saved).size, (8, 8))
        self.assertFalse(target.exists())  # No half file stays.
        self.assertFalse((self.root / "own" / "fox.png").exists())
        self.assertIn(str(saved), self.told[0].split("\n")[1])
        self.assertIn(saved, rescue.served_paths())

    def test_with_room_nothing_changes(self):
        target = self.root / "good" / "fox.png"
        self.assertEqual(self.save(Image.new("RGB", (8, 8)).save, target), target)
        self.assertEqual(self.told, [])

    def test_a_video_stays_where_it_was_made_when_every_drive_is_full(self):
        self.full += self.others
        made = self.root / "cache" / "clip.mp4"
        made.parent.mkdir()
        made.write_bytes(b"video")
        saved = self.save(
            lambda path: shutil.move(str(made), str(path)),
            self.root / "wanted" / "clip.mp4",
            kept=made,
        )
        self.assertEqual((saved, made.read_bytes()), (made, b"video"))
        self.assertIn(str(made), self.told[0])

    def test_a_picture_no_drive_takes_says_why(self):
        self.full += self.others
        with self.assertRaises(OSError) as caught:
            self.save(Image.new("RGB", (8, 8)).save, self.root / "wanted" / "fox.png")
        self.assertEqual(caught.exception.errno, 28)

    def test_the_page_may_show_it_and_a_guest_may_not(self):
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.integrations.media_paths import owner_media_paths
        from ruinedfooocus.server import security_policy

        saved = self.save(Image.new("RGB", (8, 8)).save, self.root / "wanted" / "fox.png")
        roots = owner_media_paths(
            shared.path_manager, SimpleNamespace(cache_paths={}), {"archive_folders": []}
        )
        self.assertIn(str(saved), roots)
        self.assertFalse(security_policy.guest_may_read(saved, "someone"))
        security_policy.grant("someone", saved)
        self.assertTrue(security_policy.guest_may_read(saved, "someone"))


if __name__ == "__main__":
    unittest.main()
