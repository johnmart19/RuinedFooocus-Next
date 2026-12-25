import { test } from "node:test";
import assert from "node:assert/strict";
import { encodeWav, speechParts } from "../voice.ts";
import { wavBytes } from "../wav.ts";

test("a reply is read in whole sentences, the first part short enough to start soon", () => {
  const parts = speechParts("One. Two is here! Three?\nFour", 12);
  assert.deepEqual(parts, ["One.", "Two is here!", "Three? Four"]);
  assert.ok(speechParts("x".repeat(30), 10).every((part) => part.length <= 10));
  assert.deepEqual(speechParts("   "), []);
});

test("dots inside numbers and addresses end no sentence", () => {
  const text = "It costs 3.50 dollars, version 2.5.1, see example.com today. Good!";
  assert.deepEqual(speechParts(text), [text]);
  assert.deepEqual(speechParts('He said "Go." Then 3.5 left.', 14), [
    'He said "Go."',
    "Then 3.5 left.",
  ]);
  assert.deepEqual(speechParts("東京です。夜です。", 5), ["東京です。", "夜です。"]);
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

test("a WAV file holds its channels in turns", () => {
  const bytes = wavBytes([new Float32Array([0, 1]), new Float32Array([-1, 0])], 44100);
  const view = new DataView(bytes.buffer);
  assert.equal(view.getUint16(22, true), 2);
  assert.equal(view.getUint32(28, true), 44100 * 4);
  assert.deepEqual(
    [44, 46, 48, 50].map((at) => view.getInt16(at, true)),
    [0, -0x8000, 0x7fff, 0],
  );
});
