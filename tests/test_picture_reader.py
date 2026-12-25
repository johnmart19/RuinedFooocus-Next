"""A chat model's own picture reader: found, offered, never downloaded without a word."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.features.chat import borrowed_eyes, llama_vision, model_discovery
from ruinedfooocus.features.chat.attachment_retrieval import (
    InlineAttachmentTurn,
    page_texts,
    without_text,
)
from ruinedfooocus.features.chat.attachments import Attachment


class FindTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "Fox-2-9B-UD-Q4_K_XL.gguf"
        self.model.write_bytes(b"x" * 40)

    def find(self, size=40, name="mmproj-F16.gguf", **options):
        def answer(url, params=None):
            files = [
                {"rfilename": self.model.name, "size": size, "lfs": {"sha256": "a" * 64}},
                {"rfilename": name, "size": 7, "lfs": {"sha256": "b" * 64}},
            ]
            if params and dict(params).get("search"):
                return [{"id": "maker/Fox-2-9B-GGUF", "siblings": files}]
            return {"sha": "c0ffee", "siblings": files}

        with patch.object(model_discovery, "_get", side_effect=answer):
            return model_discovery.find_projector(self.model, self.root / "cache", **options)

    def test_the_reader_beside_the_same_file_is_found_and_named_for_the_model(self):
        found = self.find()
        self.assertEqual(found["filename"], "mmproj-Fox-2-9B-F16.gguf")
        self.assertEqual(
            found["url"],
            "https://huggingface.co/maker/Fox-2-9B-GGUF/resolve/c0ffee/mmproj-F16.gguf",
        )
        self.assertEqual((found["bytes"], found["sha256"]), (7, "b" * 64))

    def test_another_file_of_that_name_gives_no_reader(self):
        self.assertIsNone(self.find(size=41))

    def test_a_repository_without_a_reader_gives_none(self):
        self.assertIsNone(self.find(name="readme.gguf"))


class ReaderFileTests(unittest.TestCase):
    def test_a_reader_counts_only_when_it_is_on_this_pc(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = SimpleNamespace(get_model_folders=lambda _kind: [folder])
            with patch.object(llama_vision, "vision_entry", return_value={"mmproj": "m.gguf"}):
                self.assertIsNone(llama_vision.reader_file(manager, {}, "a.gguf"))
                Path(folder, "m.gguf").write_bytes(b"x")
                self.assertEqual(
                    llama_vision.reader_file(manager, {}, "a.gguf"), Path(folder, "m.gguf")
                )
                self.assertIsNone(
                    llama_vision.reader_file(manager, {"llama_mmproj": "None"}, "a.gguf")
                )


class BorrowedEyesTests(unittest.TestCase):
    def setUp(self):
        self.asked = []

        def complete_text(messages, check_cancelled=None):
            self.asked.append(messages[0]["content"])
            return f"Text {len(self.asked)}\nsecond line"

        self.reader = borrowed_eyes.Reader(
            SimpleNamespace(complete_text=complete_text), lambda: None
        )

    def test_a_scan_gets_the_text_of_its_pages(self):
        blank = "\n".join(f"[Page {number}]\n" for number in range(1, 16))
        places = tuple((2 * n - 1, 2 * n, n) for n in range(1, 16))
        scan = Attachment("D1", "scan.pdf", blank, 9, places)
        note = Attachment("D2", "note.txt", "hello", 5)
        turn = InlineAttachmentTurn((scan, note), "What is on page 14?", {"D1": b"%PDF-"})
        self.assertTrue(without_text(turn.files))
        with patch(
            "ruinedfooocus.features.chat.document_extraction.page_pictures",
            side_effect=lambda _raw, numbers, **_options: {numbers[0]: ["anBn"]},
        ):
            read = self.reader.scans(turn)
        texts = page_texts(read.files[0])
        # The page asked for and the first ones, twelve in all; the rest is named as unread.
        self.assertEqual(sorted(texts), [*range(1, 12), 14])
        self.assertTrue(texts[1].startswith("Text 1\nsecond line"))
        self.assertIn("15 pages only these were read", texts[14])
        self.assertEqual(read.files[1], note)

    def test_every_attached_picture_is_described_with_the_question(self):
        messages = [{"role": "user", "content": "What does the sign say?"}]
        with patch.object(llama_vision, "image_content", return_value={"type": "image_url"}):
            seen = self.reader.pictures(["a.png", "b.png"], messages)
        self.assertIn("[Picture 1] Text 1", seen)
        self.assertIn("[Picture 2] Text 2", seen)
        self.assertIn("What does the sign say?", self.asked[0][0]["text"])
        self.assertIsNone(self.reader.pictures([], messages))


if __name__ == "__main__":
    unittest.main()
