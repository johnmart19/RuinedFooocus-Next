import assert from "node:assert/strict";
import { test } from "node:test";
import { counterpart, speedChange } from "../compareModels.ts";

test("small differences are noise", () => {
  assert.equal(speedChange(10, 9.9), 0);
  assert.equal(speedChange(10, 8), 20);
  assert.equal(speedChange(10, 12), -20);
  assert.equal(speedChange(0, 5), 0);
});

test("the model's own copy is offered first", () => {
  const names = ["other.safetensors", "sdxl/nova.int8.safetensors", "nova.safetensors"];
  assert.equal(counterpart("nova.safetensors", names), "sdxl/nova.int8.safetensors");
  assert.equal(counterpart("sdxl/nova.int8.safetensors", names), "nova.safetensors");
  assert.equal(counterpart("alone.safetensors", names), "");
});
