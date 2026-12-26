import { test } from "node:test";
import assert from "node:assert/strict";
import { outputSize, upscaleFactor } from "../outputSize.ts";

test("the saved size keeps the proportions and stays below 64 megapixels", () => {
  assert.deepEqual(outputSize(1024, 1024, 4), {
    width: 4096,
    height: 4096,
    megapixels: 16,
    limited: false,
  });
  const big = outputSize(3840, 2160, 4);
  assert.equal(big.limited, true);
  assert.ok(big.width * big.height <= 64 * 1024 ** 2);
  assert.ok(Math.abs(big.width / big.height - 16 / 9) < 0.001);
  assert.equal(outputSize(20000, 100, 2).width, 32768);
});

test("an upscaler's factor comes from the server's lists", () => {
  const factors = { "2": ["a"], "4": ["b"] };
  assert.equal(upscaleFactor(factors, "b"), 4);
  assert.equal(upscaleFactor(factors, "Off"), null);
});
