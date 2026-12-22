import assert from "node:assert/strict";
import { test } from "node:test";
import { presetIn, sameCharacter, withPreset } from "../loraPresets.ts";

const presets = [
  { label: "base", words: "momiji, white hair, wolf ears, red hat, white shirt" },
  { label: "nurse", words: "momiji, white hair, wolf ears, nurse cap, orange dress, white apron" },
];

test("choosing another preset replaces the first and keeps the user's own words", () => {
  const first = withPreset("forest, smile", presets, 0);
  assert.equal(first, "momiji, white hair, wolf ears, red hat, white shirt, forest, smile");
  const second = withPreset(first, presets, 1);
  assert.equal(
    second,
    "momiji, white hair, wolf ears, nurse cap, orange dress, white apron, forest, smile",
  );
  assert.equal(withPreset(second, presets, -1), "forest, smile");
});

test("an edited preset is still recognised", () => {
  assert.equal(presetIn("momiji, white hair, nurse cap, orange dress, forest", presets), 1);
  assert.equal(presetIn("a wolf in the forest", presets), -1);
  assert.equal(presetIn("anything", []), -1);
});

test("LoRAs of one character are found by shared looks", () => {
  const looks = {
    a: ["blonde hair", "long hair", "red eyes"],
    b: ["blonde hair", "long hair", "red eyes", "earrings"],
    c: ["blue hair", "red eyes"],
  };
  assert.deepEqual(sameCharacter(looks), ["a", "b"]);
  assert.deepEqual(sameCharacter({ a: looks.a }), []);
});
