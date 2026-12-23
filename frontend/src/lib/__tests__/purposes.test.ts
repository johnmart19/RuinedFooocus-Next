import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { gigabytes, offeredPurposes, sizeShape, starterProgress } from "../purposes.ts";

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

  it("tells how far a first model's download is", () => {
    const starter = {
      name: "Anima",
      model: "a.safetensors",
      files: [
        { name: "a.safetensors", bytes: 300 },
        { name: "b.safetensors", bytes: 100 },
      ],
      bytes: 400,
      fits: true,
      license: "",
      license_url: "",
    };
    const item = (filename: string, status: string, received_bytes: number) => ({
      filename,
      status,
      received_bytes,
    });
    assert.equal(starterProgress(starter, []), null);
    assert.equal(starterProgress(starter, [item("other", "downloading", 9)]), null);
    assert.equal(
      starterProgress(starter, [
        item("a.safetensors", "downloading", 100),
        item("b.safetensors", "completed", 100),
      ]),
      50,
    );
    assert.equal(gigabytes(5.2 * 1024 ** 3), "5.2 GB");
    assert.equal(gigabytes(45.9 * 1024 ** 3), "46 GB");
  });
});
