import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { isStopShortcut } from "../shortcuts.ts";

const inside = (owns: boolean) => ({ closest: () => (owns ? {} : null) }) as unknown as EventTarget;

describe("Stop shortcut", () => {
  it("stops on an unhandled Escape on the page", () => {
    assert.equal(
      isStopShortcut({ key: "Escape", defaultPrevented: false, target: inside(false) }),
      true,
    );
  });
  it("leaves an Escape a dropdown or dialog handled", () => {
    assert.equal(
      isStopShortcut({ key: "Escape", defaultPrevented: true, target: inside(false) }),
      false,
    );
  });
  it("leaves an Escape pressed in a text field, list or dialog", () => {
    assert.equal(
      isStopShortcut({ key: "Escape", defaultPrevented: false, target: inside(true) }),
      false,
    );
  });
  it("ignores other keys", () => {
    assert.equal(isStopShortcut({ key: "Enter", defaultPrevented: false, target: null }), false);
  });
});
