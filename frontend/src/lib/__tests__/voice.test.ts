import { test } from "node:test";
import assert from "node:assert/strict";
import { encodeWav, speechParts } from "../voice.ts";

test("a reply is read in whole sentences, the first part short enough to start soon", () => {
  const parts = speechParts("One. Two is here! Three?\nFour", 12);
  assert.deepEqual(parts, ["One.", "Two is here!", "Three? Four"]);
  assert.ok(speechParts("x".repeat(30), 10).every((part) => part.length <= 10));
  assert.deepEqual(speechParts("   "), []);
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
