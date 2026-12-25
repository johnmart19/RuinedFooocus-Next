"""Documents attached to Chat: PDFs are read, and short ones need no search model."""

import unittest
from base64 import b64decode
from types import SimpleNamespace

from ruinedfooocus.features.chat import attachment_retrieval as retrieval
from ruinedfooocus.features.chat.document_extraction import extract_document, page_pictures


def pdf(text):
    """A one-page PDF with ``text``."""
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    parts = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    data, starts = b"%PDF-1.4\n", []
    for number, part in enumerate(parts, 1):
        starts.append(len(data))
        data += b"%d 0 obj%s endobj\n" % (number, part)
    table = len(data)
    data += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % s for s in starts)
    return data + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % table


class ChatDocumentTests(unittest.TestCase):
    def test_the_installed_reader_reads_a_pdf(self):
        self.assertIn(
            "The harbour opens at nine",
            str(extract_document(pdf("The harbour opens at nine"), ".pdf")),
        )

    def test_a_protected_pdf_opens_with_its_password_only(self):
        from io import BytesIO

        from pypdf import PdfReader, PdfWriter

        from ruinedfooocus.features.chat.document_extraction import unlocked_pdf

        writer, locked = PdfWriter(clone_from=PdfReader(BytesIO(pdf("Secret plan")))), BytesIO()
        writer.encrypt("open me", algorithm="RC4-128")
        writer.write(locked)
        self.assertEqual(unlocked_pdf(pdf("Open plan")), b"")
        self.assertIsNone(unlocked_pdf(locked.getvalue()))
        self.assertIsNone(unlocked_pdf(locked.getvalue(), "wrong"))
        text, _ = extract_document(unlocked_pdf(locked.getvalue(), "open me"), ".pdf")
        self.assertIn("Secret plan", text)

    def test_many_short_pages_go_to_the_model_together(self):
        pages = tuple((n, n, n) for n in range(1, 19))
        text = "\n".join(f"picture-{n}.jpg" for n in range(1, 19))
        file = SimpleNamespace(source="D1", name="a.pdf", text=text, pages=pages)
        self.assertFalse(retrieval.needs_search([file]))
        turn = SimpleNamespace(files=[file])
        ranked = retrieval.rank_passages(
            retrieval.prepare_passages(turn, "Which pictures?", lambda: None), "", None, None, None
        )
        messages = [{"role": "user", "content": "Which pictures?"}]
        used = retrieval.add_references(messages, ranked, {"llm_n_ctx": 32768}, whole=True)
        self.assertEqual(used, [{"id": "D1", "name": "a.pdf"}])
        self.assertIn("picture-18.jpg", messages[0]["content"])
        self.assertIn('"pages_in_document": 18', messages[0]["content"])

    def test_a_copy_without_its_password_is_kept_for_a_day(self):
        import os
        from pathlib import Path
        import tempfile
        import time
        from unittest.mock import patch

        from ruinedfooocus.features.chat import document_extraction
        from ruinedfooocus.integrations import media_paths
        from ruinedfooocus.server.routes import chat

        with tempfile.TemporaryDirectory() as folder:
            upload = Path(folder) / "mine.pdf"
            upload.write_bytes(b"locked")
            with (
                patch.object(media_paths, "upload_folder", lambda manager=None: folder),
                patch.object(chat, "_resolve_allowed_file", Path),
                patch.object(document_extraction, "unlocked_pdf", lambda raw, password: b"open"),
            ):
                unlock = chat.unlock_document
                request = chat.UnlockRequest(path=str(upload), password="secret one")
                self.assertNotIn("secret one", repr(request))
                first, second = (Path(unlock(request)["path"]) for _ in range(2))
                self.assertTrue(first.is_file() and second.is_file())
                old = time.time() - 90000
                os.utime(first, (old, old))
                os.utime(upload, (old, old))
                unlock(request)
                self.assertFalse(first.exists())
                self.assertTrue(second.is_file() and upload.is_file())

    def test_a_small_context_keeps_what_the_question_is_about(self):
        lines = [f"Item {n} is an ordinary part.".ljust(330, ".") for n in range(11)]
        lines.append("The valve opens at 7 bar.")
        file = SimpleNamespace(source="D1", name="a.txt", text="\n".join(lines), pages=())
        self.assertFalse(retrieval.needs_search([file]))
        question = "When does the valve open?"
        turn = SimpleNamespace(files=[file])
        found = retrieval.prepare_passages(turn, question, lambda: None)
        ranked = retrieval.rank_passages(found, question, None, None, None)
        for context in (4096, 8192):
            messages = [{"role": "user", "content": question}]
            values = {"llm_n_ctx": context}
            retrieval.add_references(messages, ranked, values, whole=True, promising=found)
            text = messages[0]["content"]
            self.assertIn("7 bar", text)
            self.assertLess(text.index("Item 0 "), text.index("7 bar"))

    def test_a_short_note_goes_to_the_model_whole(self):
        def file(text):
            return SimpleNamespace(source="D1", name="note.txt", text=text, pages=())

        short, long = file("Meeting at 14:00.\nBring the blue folder."), file("word " * 20000)
        self.assertFalse(retrieval.needs_search([short]))
        self.assertTrue(retrieval.needs_search([long]))
        found = tuple(retrieval.passages(short))
        self.assertEqual(retrieval.rank_passages(found, "When?", None, None, lambda: None), found)

    def test_a_page_is_found_by_its_number_or_its_rare_words(self):
        pages = ["Contents", "Capacitor table for PMX55", "R4706 is 150K on GPIO_10", "Notes"]
        text = "\n".join(f"[Page {n}]\n{words}" for n, words in enumerate(pages, 1))
        places = tuple((2 * n - 1, 2 * n, n) for n in range(1, 5))
        files = [SimpleNamespace(source="D1", name="board.pdf", text=text, pages=places)]
        for question, page in (
            ("What is on page 2?", 2),
            ("Что на странице 4?", 4),
            ("What is the value of R4706?", 3),
            ("Show the capacitor table", 2),
            ("What is this about?", 1),
        ):
            with self.subTest(question):
                self.assertEqual(retrieval.wanted_pages(files, question)[0], ("D1", page))
        # Numbers beside other words name no page.
        for question in ("Look at photo.jpg 3", "объясни 3 строки", "See chap. 3"):
            self.assertEqual(retrieval.asked_pages(files, question), [])
        # A part is in the list of all parts and in its own drawing, which is the one to show;
        # a follow-up stays with the drawing it was about.
        lists = "[Page 1]\n" + " ".join(f"C{n}" for n in range(900))
        text = f"{lists}\n[Page 2]\nC100 1uF bypass\n[Page 3]\nC200\n[Page 4]\nC100 C300 C301 10uF"
        parts = [SimpleNamespace(source="D1", name="p.pdf", text=text, pages=places)]
        self.assertEqual(retrieval.wanted_pages(parts, "C100?", limit=1), [("D1", 2)])
        for question in ("And C100?", "And its value?"):
            found = retrieval.wanted_pages(parts, question, limit=1, earlier="On page 4?")
            self.assertEqual(found, [("D1", 4)])
        # A named page needs no search model, however long the document is.
        long = SimpleNamespace(source="D1", name="b.pdf", text=text + " x" * 9000, pages=places)
        self.assertFalse(retrieval.needs_search([long], "What is on page 2?"))
        self.assertTrue(retrieval.needs_search([long], "What is this about?"))

    def test_a_model_that_sees_gets_the_page_as_a_picture(self):
        raw = pdf("The harbour opens at nine")
        text, places = extract_document(raw, ".pdf")
        shown = page_pictures(raw, [1], ["harbour"])[1]
        self.assertTrue(all(b64decode(picture).startswith(b"\xff\xd8") for picture in shown))
        files = [SimpleNamespace(source="D1", name="note.pdf", text=text, pages=places)]
        for pictures in ({("D1", 1): shown}, {}):
            messages = [{"role": "user", "content": "When?"}]
            sources = retrieval.add_pages(messages, files, [("D1", 1)], pictures, text_budget=4000)
            self.assertEqual(sources[0]["page"], 1)
            self.assertIn("The harbour opens at nine", str(messages[0]["content"]))
            self.assertEqual("image_url" in str(messages[0]["content"]), bool(pictures))

    def test_scanned_paper_is_recognised(self):
        text, places = extract_document(pdf(""), ".pdf")
        scan = SimpleNamespace(source="D1", name="scan.pdf", text=text, pages=places)
        self.assertTrue(retrieval.without_text([scan]))


if __name__ == "__main__":
    unittest.main()
