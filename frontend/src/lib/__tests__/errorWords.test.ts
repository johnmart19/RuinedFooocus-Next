import assert from "node:assert/strict";
import { test } from "node:test";
import { errorWords } from "../errorWords.ts";

const german: Record<string, string> = {
  "The drive is full.": "Das Laufwerk ist voll.",
  "Two\nlines": "Zwei\nZeilen",
};
const t = (text: string) => german[text] ?? text;

test("the server's sentence is translated, what follows stays", () => {
  assert.equal(errorWords(t, "The drive is full."), "Das Laufwerk ist voll.");
  assert.equal(
    errorWords(t, "The drive is full.\nfox.gguf: 4 GB"),
    "Das Laufwerk ist voll.\nfox.gguf: 4 GB",
  );
  assert.equal(errorWords(t, "Two\nlines"), "Zwei\nZeilen");
  assert.equal(errorWords(t, "Something else\nx"), "Something else\nx");
});
