import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { TOOL_CHOICES, namedChoices } from "../editorTools.ts";

describe("plain names in the Editor's tools", () => {
  const t = (text: string) => text;
  it("shows only what the server offers, in the page's own order", () => {
    const shown = namedChoices(["blend", "text-overlay"], TOOL_CHOICES.COLORS, t);
    assert.deepEqual(
      shown.map((choice) => choice.value),
      ["text-overlay", "blend"],
    );
    assert.equal(shown[0].label, "Write text on it");
  });
  it("keeps a choice it does not know yet", () => {
    assert.deepEqual(namedChoices(["new-one"], TOOL_CHOICES.MASKS, t), [
      { value: "new-one", label: "new-one" },
    ]);
  });
});
