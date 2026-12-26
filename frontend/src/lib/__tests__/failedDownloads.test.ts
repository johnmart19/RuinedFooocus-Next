import assert from "node:assert/strict";
import { test } from "node:test";
import { failedTogether, failureWords, type FailureNote } from "../failedDownloads.ts";

const full = (name: string, needed: string) => ({
  name,
  error: `The drive is full. Free some space, then try again.\n${name}: ${needed} GB needed, 1.2 GB free.`,
});

/** The messages on the screen after these failures. */
function told(failures: Array<{ name: string; error: string }>) {
  let notes: FailureNote[] = [];
  for (const failed of failures) {
    const { note, files } = failedTogether(notes, failed);
    notes = [...notes.filter((other) => other !== note), { toast: failed.name, files }];
  }
  return notes.map(({ files }) => failureWords(files));
}

test("a single failed file keeps its whole message", () => {
  assert.deepEqual(told([full("a.gguf", "4.0")]), [full("a.gguf", "4.0")]);
});

test("files that fail for the same reason share one message that says it once", () => {
  const files = ["a", "b", "c", "d", "e"].map((name, n) => full(`${name}.gguf`, `${n + 2}.5`));
  assert.deepEqual(told(files), [
    {
      name: "a.gguf, b.gguf, c.gguf +2",
      error: "The drive is full. Free some space, then try again.",
    },
  ]);
});

test("a reason that names its file names them all", () => {
  const offline = (name: string) => ({
    name,
    error: `Offline mode: downloads need a connection (${name}).`,
  });
  assert.deepEqual(told([offline("a.gguf"), offline("b.gguf")]), [
    { name: "a.gguf, b.gguf", error: offline("a.gguf, b.gguf").error },
  ]);
});

test("different reasons stay apart, whatever comes between them", () => {
  const gone = { name: "c.gguf", error: "x.co refused this file (HTTP 403)." };
  const other = { name: "d.gguf", error: "x.co refused this file (HTTP 451)." };
  const messages = told([full("a.gguf", "4.0"), gone, full("b.gguf", "2.0"), other]);
  assert.deepEqual(
    messages.map(({ name }) => name),
    ["c.gguf", "a.gguf, b.gguf", "d.gguf"],
  );
});

test("the same file failing again is named once", () => {
  const again = [full("a.gguf", "4.0"), full("a.gguf", "3.0")];
  assert.deepEqual(told(again), [again[1]]);
});
