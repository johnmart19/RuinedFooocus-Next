import { test } from "node:test";
import assert from "node:assert/strict";
import { documentSearchOptions } from "../documentSearch.ts";

const t = (text: string, vars: Record<string, string | number> = {}) =>
  Object.entries(vars).reduce((out, [key, value]) => out.replace(`{${key}}`, String(value)), text);
const row = (id: string, installed: boolean) => ({
  id,
  label: id.toUpperCase(),
  note: "Small",
  bytes: 300 * 1024 ** 2,
  installed,
  licence: "MIT",
});
const settings = {
  rag_embedding_choices: [row("a", true), row("b", false)],
  rag_embedding_auto: "a",
};

test("the list says what Auto takes now, what is installed and what a download takes", () => {
  const [auto, first, second] = documentSearchOptions(settings, "Auto", t);
  assert.deepEqual([auto.value, auto.detail], ["Auto", "Now: A"]);
  assert.deepEqual([first.label, first.detail], ["A", "Small · Installed · MIT"]);
  assert.match(second.label, /300 MB/);
  assert.equal(second.detail, "Small · MIT");
});

test("a chosen file that is gone stays in the list, by its name", () => {
  const gone = documentSearchOptions(settings, "file:D:\\models\\mine.gguf", t).at(-1);
  assert.equal(gone?.label, "mine.gguf");
  assert.match(gone?.detail ?? "", /Not found/);
});
