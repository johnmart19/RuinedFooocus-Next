# Private document ingestion

## PDF dependency contract

PDF text and page pictures come from pypdfium2 (PDFium, the engine in Chrome; BSD-3-Clause and Apache-2.0), pinned in
`pip/modules.txt` with wheels for Windows and Linux, about 4 MB. It opens protected files that ask for no password.
pypdf, pinned there and in `resources/document_parsers.json`, reads the text only when pypdfium2 is missing: without
page pictures and without protected files. Installing follows the unified package plan; attaching a file never installs
a package.

## Capture, extraction and lifecycle

The existing owner-only native file picker and the optional `rf_attachments`
API field accept `.pdf` and `.docx` through the same attachment decoder. There is
no new upload cache, filesystem/path resolver, remote fetch, pickle or document
execution. `chat/document_extraction.py` uses the bounded I/O preparation lane;
`_document_worker.py` receives bytes on stdin and returns small UTF-8 JSON.
Source IDs, owner/tab capability, conversation and revision fences remain with
`attachments.py`; a failed batch publishes no partial sources.

A PDF or DOCX must fit 64 MB and its text 4 MB; text files 256 KiB.
The worker has a 60-second deadline and 1 GiB process-memory cap (Windows
Job Object / POSIX address space), and the canonical
child owner bounds output and terminates descendants
on failure or cancellation. The child denies external file opens, sockets and
process execution after loading its trusted parser. This is an additional Python
guard, not an OS security sandbox. Parsing never grants shared compute admission.

PDF text keeps Unicode and exact numbers, with trusted page boundaries for citations. `page_pictures` renders pages as
JPEG, 2,000 px on the longer side. `attachment_retrieval.wanted_pages` chooses the pages for a question and `add_pages`
adds their text, and for a model with vision their pictures, to the last user message.

DOCX uses standard-library ZIP/Expat, with at most 4,096 entries, 256 MiB total
declared expanded size, 16 MiB `word/document.xml`, 64 XML levels and 2,000,000
elements. It reads only body text, paragraph/table separators and explicit breaks.
DTD/entities, encrypted ZIP entries, unsafe/duplicate member names and unsupported
compression are rejected. External relationships, field instructions, macros,
embedded objects, headers, footnotes and page layout are never interpreted.

A PDF's bytes stay in memory for the request that shows its pages; other originals leave scope after extraction. Text remains transient owner
conversation/request data, outside model settings, saved chat history and activity
summaries. `.rag` v1 exports inline extracted text with the original plain filename;
it contains no binary payload or parser/page state. Import never reparses or fetches
a document, and citations then refer to extracted text lines only.

## Tests

`tests/test_chat_documents.py` reads a real small PDF with the installed reader, finds pages by number and by rare
words, checks that a page reaches a model with vision as a picture and any other as text, and recognises a scan.

```powershell
python tools/check_cpu.py
```

When updating pypdf, refresh `resources/document_parsers.json` (version, wheel, size, SHA-256) with its pin. Run the
tests above after updating either package.
Model-based answer quality, supported embedded/direct-vision paths and GPU
embeddings remain in the acceptance inventory.
