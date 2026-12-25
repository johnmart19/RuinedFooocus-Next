import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { errorWords, FILLED_SENTENCES } from "../errorWords.ts";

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

test("a sentence with a name or a number is translated around it", () => {
  const said = "{host} is limiting downloads (HTTP 429). Wait a few minutes, then retry.";
  const words: Record<string, string> = {
    [said]: "Zu viele Downloads von {host} (HTTP 429).",
    "{name}: {needed} GB needed, {free} GB free.": "{name}: {needed} GB nötig, {free} GB frei.",
  };
  const german = (text: string) => words[text] ?? text;
  assert.equal(
    errorWords(german, said.replace("{host}", "civitai.com")),
    "Zu viele Downloads von civitai.com (HTTP 429).",
  );
  assert.equal(
    errorWords(german, "Full.\nfox (1).$&.gguf: 4.1 GB needed, 2.0 GB free."),
    "Full.\nfox (1).$&.gguf: 4.1 GB nötig, 2.0 GB frei.",
  );
});

test("each of these sentences is known to the translations", () => {
  const known = JSON.parse(
    readFileSync(
      new URL("../../../../ruinedfooocus/resources/translations/legacy-keys.json", import.meta.url),
      "utf8",
    ),
  );
  assert.deepEqual(
    FILLED_SENTENCES.filter((sentence) => !known[sentence]),
    [],
  );
});
