import assert from "node:assert/strict";
import { test } from "node:test";
import { chatFileKind, documentLimit } from "../chatFiles.ts";

test("a dropped or pasted file is a picture, a document, or nothing Chat reads", () => {
  assert.equal(chatFileKind({ name: "photo.png", type: "image/png" }), "picture");
  assert.equal(chatFileKind({ name: "Report.PDF", type: "application/pdf" }), "document");
  // Windows gives no type for Markdown.
  assert.equal(chatFileKind({ name: "notes.md", type: "" }), "document");
  assert.equal(chatFileKind({ name: "clip.mp4", type: "video/mp4" }), null);
});

test("a text file may be smaller than a PDF or Word document", () => {
  assert.equal(documentLimit("notes.txt"), 256 * 1024);
  assert.equal(documentLimit("Report.PDF"), 64 * 1024 ** 2);
  assert.equal(documentLimit("letter.docx"), 64 * 1024 ** 2);
});
