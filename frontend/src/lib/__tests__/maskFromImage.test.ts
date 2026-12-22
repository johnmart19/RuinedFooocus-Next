import assert from "node:assert/strict";
import { test } from "node:test";
import { maskPixels } from "../maskFromImage.ts";

test("a cutout selects by transparency, a grey mask by brightness", () => {
  const cutout = maskPixels(new Uint8ClampedArray([10, 20, 30, 255, 200, 200, 200, 0]));
  assert.deepEqual([...cutout], [255, 255, 255, 255, 255, 255, 255, 0]);
  const grey = maskPixels(new Uint8ClampedArray([255, 255, 255, 255, 0, 0, 0, 255]));
  assert.deepEqual([...grey], [255, 255, 255, 255, 255, 255, 255, 0]);
});
