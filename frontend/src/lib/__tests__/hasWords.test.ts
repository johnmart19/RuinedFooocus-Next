import { test } from "node:test";
import assert from "node:assert/strict";

import { hasWords } from "../hasWords.ts";

test("finds the words in any order, across the texts, without regard to case", () => {
  assert.ok(hasWords("scarf RED", "red_scarf_v2.safetensors"));
  assert.ok(hasWords("momiji anima", "Momiji Inubashiri", undefined, "Anima V1"));
  assert.ok(hasWords("ЧЕРВОНИЙ шарф", "Шарф, червоний"));
  assert.ok(hasWords("  ", "anything"));
});

test("every word has to be there", () => {
  assert.ok(!hasWords("red hat", "red scarf"));
  assert.ok(!hasWords("red", null));
});
