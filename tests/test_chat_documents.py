"""Documents attached to Chat: PDFs are read, and short ones need no search model."""

import unittest
from types import SimpleNamespace

from ruinedfooocus.features.chat import attachment_retrieval as retrieval
from ruinedfooocus.features.chat.document_extraction import extract_document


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

    def test_a_short_note_goes_to_the_model_whole(self):
        def file(text):
            return SimpleNamespace(source="D1", name="note.txt", text=text, pages=())

        short, long = file("Meeting at 14:00.\nBring the blue folder."), file("word " * 20000)
        self.assertFalse(retrieval.needs_search([short]))
        self.assertTrue(retrieval.needs_search([long]))
        found = tuple(retrieval.passages(short))
        self.assertEqual(retrieval.rank_passages(found, "When?", None, None, lambda: None), found)


if __name__ == "__main__":
    unittest.main()
