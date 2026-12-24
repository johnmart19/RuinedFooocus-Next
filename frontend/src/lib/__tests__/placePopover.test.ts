import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { nextStop } from "../focusOrder.ts";
import { placePopover } from "../placePopover.ts";

const view = { width: 1440, height: 900 };

describe("a panel opens at its button", () => {
  it("below a button at the top, right edges in line", () => {
    const place = placePopover({ left: 1279, top: 12, right: 1384, bottom: 44 }, 384, view);
    assert.deepEqual(place, { left: 1000, top: 52, maxHeight: 840 });
  });

  it("beside a button at the foot of the sidebar", () => {
    const place = placePopover({ left: 12, top: 784, right: 211, bottom: 820 }, 384, view);
    assert.deepEqual(place, { left: 219, bottom: 80, maxHeight: 812 });
  });

  it("inside a narrow window", () => {
    const phone = { width: 390, height: 844 };
    const place = placePopover({ left: 16, top: 134, right: 121, bottom: 166 }, 374, phone);
    assert.equal(place.left, 8);
  });
});

describe("Tab inside a dialog", () => {
  const stops = ["a", "b", "c"];
  it("turns round at both ends", () => {
    assert.equal(nextStop(stops, "c", false), "a");
    assert.equal(nextStop(stops, "a", true), "c");
  });
  it("comes in from outside and leaves the middle to the browser", () => {
    assert.equal(nextStop(stops, null, false), "a");
    assert.equal(nextStop(stops, "elsewhere", true), "c");
    assert.equal(nextStop(stops, "b", false), null);
    assert.equal(nextStop([], null, false), null);
  });
});
