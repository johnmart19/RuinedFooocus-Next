import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { offeredPurposes, sizeShape } from "../purposes.ts";

describe("the simple choices for a new picture", () => {
  it("offers only purposes with an installed model", () => {
    assert.deepEqual(
      offeredPurposes({ text: "minimax", quick: "klein" }).map((purpose) => purpose.id),
      ["text", "quick"],
    );
    assert.deepEqual(offeredPurposes(undefined), []);
  });

  it("names a size by its shape", () => {
    assert.equal(sizeShape("4096x2304 (16:9 · ComfyUI preset)"), "Wide, for banners");
    assert.equal(sizeShape("1024x1024"), "Square");
    assert.equal(sizeShape("1152x896 (9:7)"), "Landscape");
    assert.equal(sizeShape("896x1152"), "Portrait");
    assert.equal(sizeShape("768x1344"), "Tall, for phones");
    assert.equal(sizeShape("Custom..."), null);
  });
});
