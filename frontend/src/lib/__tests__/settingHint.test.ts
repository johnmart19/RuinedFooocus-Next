import { test } from "node:test";
import assert from "node:assert/strict";

import { splitHint } from "../settingHint.ts";

test("shows a hint's first sentence and keeps the rest for the (i)", () => {
  assert.deepEqual(splitHint("Frees memory now. The next job loads its model again."), {
    first: "Frees memory now.",
    rest: "The next job loads its model again.",
  });
  assert.deepEqual(splitHint("Only one sentence."), { first: "Only one sentence.", rest: "" });
  assert.deepEqual(splitHint("No full stop"), { first: "No full stop", rest: "" });
});

test("does not cut a hint after an abbreviation, in a number or inside brackets", () => {
  for (const text of [
    "Use a short name, e.g. a laptop's.",
    "Models such as FLUX.2 Klein 9B need one.",
    "Kept small (one file. No more) on the disk.",
    "Ein kurzer Name, z.B. der des Laptops.",
  ])
    assert.deepEqual(splitHint(text), { first: text, rest: "" });
});

test("cuts Chinese and Japanese, which put no space after a sentence", () => {
  assert.deepEqual(splitHint("すぐに解放します。次のジョブで読み込みます。"), {
    first: "すぐに解放します。",
    rest: "次のジョブで読み込みます。",
  });
});
