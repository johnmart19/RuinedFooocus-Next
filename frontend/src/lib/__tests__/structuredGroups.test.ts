import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { ensureSelection, groupOptions } from "../structuredGroups.ts";

const opt = (name: string, kind: string, template = "t") => ({
  name,
  label: name,
  kind,
  targets: [{ template, key: name }],
});

describe("structured settings in the panel", () => {
  it("a template's crops and curves gather where the first stood", () => {
    const items = groupOptions(
      [
        opt("a", "INT"),
        opt("c1", "BOX"),
        opt("r", "CURVE"),
        opt("c2", "BOX"),
        opt("g", "CURVE"),
        opt("l", "BOXES"),
      ],
      { crops: "Crops", curves: "Curves" },
    );
    assert.deepEqual(
      items.map((i) =>
        i.type === "one"
          ? i.option.name
          : `${i.group.kind}:${i.group.options.map((o) => o.name).join(",")}`,
      ),
      ["a", "crops:c1,c2", "curves:r,g", "layout:l"],
    );
  });
  it("crops of different templates stay apart; one crop keeps its name", () => {
    const items = groupOptions([opt("c1", "BOX", "x"), opt("c2", "BOX", "y")], {
      crops: "Crops",
      curves: "Curves",
    });
    assert.equal(items.length, 2);
    assert.equal(items[0].type === "group" && items[0].group.label, "c1");
  });
  it("selection stays valid through removals and resets", () => {
    assert.equal(ensureSelection(2, 3), 2);
    assert.equal(ensureSelection(2, 2), 1); // the third was removed
    assert.equal(ensureSelection(-1, 2), 0); // after a reset
    assert.equal(ensureSelection(0, 0), -1); // the last was removed
  });
});
