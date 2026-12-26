import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  gigabytes,
  offered,
  sizeShape,
  starterProgress,
  startersFor,
  type Starters,
} from "../purposes.ts";

describe("the simple choices for a new picture", () => {
  it("offers a first model only when the card holds it, smallest first", () => {
    const starters = (fits: Record<string, boolean | null>) =>
      ({
        items: {
          text: { bytes: 46, fits: fits.text },
          photo: { bytes: 18, fits: fits.photo },
          anime: { bytes: 5, fits: fits.anime },
          quick: { bytes: 15, fits: fits.quick },
        },
      }) as unknown as Starters;
    const shown = (fits: Record<string, boolean | null>) =>
      startersFor(starters(fits)).map((purpose) => purpose.id);
    const all = { text: true, photo: true, anime: true, quick: true };
    assert.deepEqual(shown(all), ["anime", "quick", "photo", "text"]);
    assert.deepEqual(shown({ ...all, text: false, photo: false }), ["anime", "quick"]);
    // A small card: the smallest alone, not a list of things that crawl.
    assert.deepEqual(shown({ text: false, photo: false, anime: false, quick: false }), ["anime"]);
    // Without a card nothing is known about it.
    assert.equal(shown({ text: null, photo: null, anime: null, quick: null }).length, 4);
  });

  it("offers the smaller files to a card that does not hold the full ones", () => {
    const small = { model: "s", files: [], bytes: 8, vram_bytes: 6, fits: true };
    const full = { model: "f", files: [], bytes: 15, vram_bytes: 10, fits: false };
    const starter = { ...full, name: "Klein", small, license: "", license_url: "" };
    assert.equal(offered(starter), small);
    assert.equal(offered({ ...starter, fits: true }).bytes, 15);
    assert.equal(offered({ ...starter, small: null }).bytes, 15);
    // It counts as fitting, and is sorted by what is really downloaded.
    const items = { quick: starter, photo: { ...starter, small: null }, anime: undefined };
    const starters = { items, free_disk: null, offline: false } as unknown as Starters;
    assert.deepEqual(
      startersFor(starters).map((purpose) => purpose.id),
      ["quick"],
    );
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
