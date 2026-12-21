import { test } from "node:test";
import assert from "node:assert/strict";
import { encodeWav, speechLanguage, speechParts } from "../voice.ts";

test("a reply is read in whole sentences, the first part short enough to start soon", () => {
  const parts = speechParts("One. Two is here! Three?\nFour", 12);
  assert.deepEqual(parts, ["One.", "Two is here!", "Three? Four"]);
  assert.ok(speechParts("x".repeat(30), 10).every((part) => part.length <= 10));
  assert.deepEqual(speechParts("   "), []);
});

test("the reading language follows the script, else the app's language the voice has", () => {
  const kokoro = ["en-us", "en-gb", "es", "fr-fr", "ja", "pt-br", "zh"];
  assert.equal(speechLanguage("こんにちは", "en", kokoro), "ja");
  assert.equal(speechLanguage("你好", "en", kokoro), "zh");
  assert.equal(speechLanguage("Bonjour", "fr", kokoro), "fr");
  assert.equal(speechLanguage("Olá", "pt-BR", kokoro), "pt");
  assert.equal(speechLanguage("Hello", "en", kokoro), "en-us");
  // No voice for the app's language: English rather than silence.
  assert.equal(speechLanguage("Hallo", "de", kokoro), "en");
});

test("a recording becomes 16-bit mono PCM WAV", async () => {
  const wav = encodeWav(new Float32Array([0, 1, -1, 0.5]), 16000);
  const bytes = new DataView(await wav.arrayBuffer());
  assert.equal(wav.size, 44 + 8);
  assert.equal(bytes.getUint16(22, true), 1); // mono
  assert.equal(bytes.getUint32(24, true), 16000);
  assert.equal(bytes.getInt16(46, true), 0x7fff);
  assert.equal(bytes.getInt16(48, true), -0x8000);
});
