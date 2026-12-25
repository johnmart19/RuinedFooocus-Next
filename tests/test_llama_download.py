"""llama.cpp's archive: a broken download goes on, and only from GitHub's own hosts."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import requests

from ruinedfooocus.backends.llama import llama_update

BODY = bytes(range(1, 251)) * 40_000  # 10 MB.
STORE = "https://release-assets.githubusercontent.com/archive?sig=1"


class _Answer:
    def __init__(self, status=200, chunks=(), *, location=None, content_range=None, fail=None):
        self.status_code, self.chunks, self.fail = status, chunks, fail
        self.is_redirect = location is not None
        self.headers = {"Location": location, "Content-Range": content_range}

    def iter_content(self, _size):
        yield from self.chunks
        if self.fail:
            raise self.fail

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / "llama.zip"
        self.candidate = llama_update.PrebuiltUpdate(
            "CPU",
            "b1",
            "llama.zip",
            f"{llama_update._DOWNLOAD}/b1/llama.zip",
            hashlib.sha256(BODY).hexdigest(),
            len(BODY),
            True,
        )
        root = patch.object(
            llama_update,
            "native_runtime_root",
            side_effect=lambda _name, *parts: self.root.joinpath(*parts),
        )
        root.start()
        self.addCleanup(root.stop)
        self.asked = []

    def download(self, store, location=STORE, check=None):
        def get(url, **options):
            wanted = options["headers"].get("Range")
            self.asked.append((url, wanted))
            self.assertFalse(options["allow_redirects"])
            if url == self.candidate.url:
                return _Answer(302, location=location)
            return store(int(wanted[6:-1]) if wanted else 0)

        with patch("requests.get", side_effect=get), patch("time.sleep"):
            llama_update._download(
                self.candidate, self.archive, lambda *_: None, check_cancelled=check
            )

    @staticmethod
    def rest(start):
        size = len(BODY)
        return _Answer(
            206 if start else 200,
            (BODY[start:],),
            content_range=f"bytes {start}-{size - 1}/{size}" if start else None,
        )

    def test_a_lost_connection_goes_on_from_what_is_there(self):
        breaks = [3_000_000, 2_000_000]

        def store(start):
            if not breaks:
                return self.rest(start)
            answer = self.rest(start)
            answer.chunks = (BODY[start : start + breaks.pop(0)],)
            answer.fail = requests.ConnectionError("gone")
            return answer

        with patch.object(llama_update.time, "monotonic", side_effect=iter(range(10**6))):
            self.download(store)
        self.assertEqual(self.archive.read_bytes(), BODY)
        ranges = [wanted for url, wanted in self.asked if url == STORE]
        self.assertEqual(ranges, [None, "bytes=3000000-", "bytes=5000000-"])

    def test_a_refusal_keeps_it_for_the_next_start(self):
        part = llama_update._partial(self.candidate)
        part.parent.mkdir()
        part.write_bytes(BODY[:4_000_000])
        with self.assertRaisesRegex(RuntimeError, "429"):
            self.download(lambda _start: _Answer(429))
        self.assertEqual(part.stat().st_size, 4_000_000)
        self.download(self.rest)
        self.assertEqual(self.archive.read_bytes(), BODY)
        self.assertFalse(part.exists())

    def test_another_host_is_never_asked(self):
        for location in (
            "https://example.org/archive",
            "http://release-assets.githubusercontent.com/archive",
            "https://user:pass@release-assets.githubusercontent.com/archive",
        ):
            with self.assertRaisesRegex(RuntimeError, "unexpected redirect"):
                self.download(self.rest, location=location)
        self.assertEqual({url for url, _ in self.asked}, {self.candidate.url})

    def test_a_wrong_archive_is_not_kept(self):
        wrong = _Answer(200, (bytes(len(BODY)),))
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            self.download(lambda _start: wrong)
        self.assertFalse(self.archive.exists())
        self.assertFalse(llama_update._partial(self.candidate).exists())

    def test_what_a_kill_left_is_removed_later(self):
        from ruinedfooocus.core import leftovers

        gone = [self.root / "b1" / name for name in (".staging-llama-ab12cd_9", "tmpab12cd_9")]
        kept = [self.root / "b1" / "llama-cpu", self.root / "selected"]
        for folder in gone + kept:
            folder.mkdir(parents=True)
        later = self.root.stat().st_mtime + 2 * leftovers.DAY
        leftovers.prune([], llama_root=self.root, now=later)
        self.assertEqual([one for one in gone if one.exists()], [])
        self.assertTrue(all(one.exists() for one in kept))


if __name__ == "__main__":
    unittest.main()
