import { test } from "node:test";
import assert from "node:assert/strict";
import { baseFamily } from "../draftLoras.ts";

test("a LoRA's family finds the models it runs on", () => {
  assert.equal(baseFamily("Pony"), baseFamily("SDXL"));
  assert.equal(baseFamily("NoobAI"), baseFamily("SDXL 1.0"));
  assert.equal(baseFamily("Krea 2"), baseFamily("Krea2"));
  assert.notEqual(baseFamily("Anima"), baseFamily("SDXL"));
  assert.equal(baseFamily(null), "");
});
