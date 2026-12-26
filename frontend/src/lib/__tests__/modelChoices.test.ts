import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { firstChoices, type Choice } from "../modelChoices.ts";

const GB = 1024 ** 3;
const model = (template: string, size: number | null, vram: number | null, more = {}): Choice => ({
  template,
  title: template,
  family: template,
  page: null,
  installed: false,
  can_create: true,
  missing_bytes: size && size * GB,
  vram_bytes: vram && vram * GB,
  ...more,
});

describe("models a page without one offers", () => {
  const items = [
    model("large", 30, 20),
    model("small", 2, 4),
    model("small twin", 3, 4, { family: "small" }),
    model("middle", 6, 7),
    model("unknown", null, null),
    model("editor", 1, 2, { edit_only: true }),
    model("tool", 1, 2, { can_create: false }),
    model("here", 1, 2, { installed: true }),
  ];
  const names = (gpu: number | null) =>
    firstChoices(items, gpu === null ? null : gpu * GB).map((item) => [item.template, item.fits]);

  it("puts what the card holds first and names the rest honestly", () => {
    assert.deepEqual(names(8), [
      ["small", true],
      ["middle", true],
      ["large", false],
    ]);
    // Nothing fits a small card: the least demanding first.
    assert.deepEqual(names(3), [
      ["small", false],
      ["middle", false],
      ["large", false],
    ]);
    assert.deepEqual(names(null)[0], ["small", null]);
  });
});
