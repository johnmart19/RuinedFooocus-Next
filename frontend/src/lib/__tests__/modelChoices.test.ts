import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { betterChoice, describeChoice, firstChoices, type Choice } from "../modelChoices.ts";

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

  it("does not begin with a tool that is only tagged as making pictures", () => {
    const tagged = { kind: "image", tasks: ["Text to Image"] };
    const depth = model("depth", 1, 2, { ...tagged, editor_kind: "image" });
    const found = firstChoices([depth, model("draws", 5, 6, tagged)], 8 * GB);
    assert.deepEqual(
      found.map((item) => item.template),
      ["draws"],
    );
  });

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

  it("puts the suggested model first, but only where the card holds it", () => {
    const all = [model("small", 2, 4), model("good", 11, 10, { suggested: true })];
    const first = (gpu: number | null) => firstChoices(all, gpu && gpu * GB)[0].template;
    assert.equal(first(24), "good");
    for (const gpu of [8, 3, null]) assert.equal(first(gpu), "small");
    assert.equal(betterChoice(all, 24 * GB)?.template, "good");
    assert.equal(betterChoice(all, 8 * GB), undefined);
    assert.equal(betterChoice(all, null), undefined);
    const here = model("good", 11, 10, { suggested: true, installed: true });
    assert.equal(betterChoice([all[0], here], 24 * GB), undefined);
  });

  it("offers what people use before what is merely small, and what starts from words", () => {
    const tasks = ["Text to Video"];
    const video = (name: string, size: number, vram: number, usage: number, more = {}) =>
      model(name, size, vram, { kind: "video", tasks, usage, ...more });
    const all = [
      video("tiny old", 3, 4, 0),
      video("loved", 30, 16, 9000),
      video("known", 16, 11, 17),
      video("as known", 5, 11, 14),
      video("motion transfer", 18, 16, 1000, { tasks: ["Motion Control"] }),
    ];
    const names = (gpu: number) => firstChoices(all, gpu * GB).map((item) => item.template);
    // About as widely used: the smaller download first.
    assert.deepEqual(names(24), ["loved", "as known", "known"]);
    // Only a few fit here: the rest follows, the least demanding first.
    assert.deepEqual(names(8), ["tiny old", "known", "as known"]);
    // Nothing starts from words: better these than nothing.
    assert.deepEqual(
      firstChoices([all[4]], 24 * GB).map((item) => item.template),
      ["motion transfer"],
    );
  });

  it("says in one line what a model does", () => {
    const t = (text: string) => text;
    const tasks = ["Text to Video", "Video", "Image to Video"];
    assert.equal(
      describeChoice(model("wan", 1, 2, { tasks }), t),
      "Text to Video · Image to Video",
    );
    const titled = model("Wan: Text to Video", 1, 2, { tasks });
    assert.equal(describeChoice(titled, t), "Image to Video");
    // In another language the task still says what the English title means.
    assert.equal(
      describeChoice(titled, (text) => `de ${text}`),
      "de Text to Video · de Image to Video",
    );
    const about = ["Only the shape.", "Needs several sides."];
    assert.equal(
      describeChoice(model("mesh", 1, 2, { tasks, about }), t),
      "Only the shape. Needs several sides.",
    );
    assert.equal(describeChoice(model("plain", 1, 2), t), "");
  });

  it("takes a model's smaller files where the card does not hold the full ones", () => {
    const small = { purpose: "quick", missing_bytes: 8 * GB, vram_bytes: 6 * GB };
    const item = model("klein", 15, 10, { small });
    const [onSmall] = firstChoices([item], 8 * GB);
    assert.deepEqual(
      [onSmall.purpose, onSmall.missing_bytes, onSmall.vram_bytes, onSmall.fits],
      ["quick", 8 * GB, 6 * GB, true],
    );
    for (const gpu of [24 * GB, null])
      assert.equal(firstChoices([item], gpu)[0].purpose, undefined);
    // Its parts are on the disk already: the full model is what a download would bring.
    const there = model("klein", 15, 10, { small: { ...small, missing_bytes: 0 } });
    assert.equal(firstChoices([there], 8 * GB)[0].purpose, undefined);
  });
});
