import assert from "node:assert/strict";
import test from "node:test";
import { hasGenerationSettings } from "../generationText.ts";

test("copied generation parameters are recognized", () => {
  const text =
    "1girl, solo\nNegative prompt: bad hands\nSteps: 30, Sampler: Euler a, CFG scale: 5, Seed: 7, Size: 832x1216";
  assert.equal(hasGenerationSettings(text), true);
});

test("an ordinary prompt is not", () => {
  assert.equal(hasGenerationSettings("a dancer practising Steps: 3 of a waltz"), false);
  assert.equal(hasGenerationSettings("Steps: 12 of a stone stairway"), false);
  assert.equal(hasGenerationSettings(""), false);
});
