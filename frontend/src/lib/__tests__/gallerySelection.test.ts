import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { GalleryItem } from "../../api/types.ts";
import { pick, picksOnPage, selectionOnPage } from "../gallerySelection.ts";

const image: GalleryItem = {
  path: "first/result.png",
  relative_path: "first/result.png",
  filename: "result.png",
  image_url: "/image",
  thumbnail_url: "/thumb",
  prompt: "",
  model: "",
  kind: "image",
};

describe("Gallery selection after a list response", () => {
  it("closes the viewer for an empty filter or a namesake in another folder", () => {
    const open = { item: image, focused: true };
    assert.equal(selectionOnPage(open, []), null);
    assert.equal(selectionOnPage(open, [{ ...image, path: "other/result.png" }]), null);
  });

  it("keeps the current view and refreshes the selected file after reordering", () => {
    const updated = { ...image, prompt: "updated" };
    const page = [{ ...image, path: "new.png" }, updated];
    for (const focused of [true, false]) {
      assert.deepEqual(selectionOnPage({ item: image, focused }, page), { item: updated, focused });
    }
  });

  it("does not reopen a drawer closed during a refresh", () => {
    assert.equal(selectionOnPage(null, [image]), null);
  });
});

describe("selecting several Gallery files", () => {
  const items = ["a", "b", "c", "d"].map((path) => ({ path }));

  it("a click checks and unchecks one file", () => {
    const one = pick(new Set(), items, "b", null);
    assert.deepEqual([...one], ["b"]);
    assert.deepEqual([...pick(one, items, "b", null)], []);
    assert.deepEqual([...one], ["b"]); // the old selection is not changed
  });

  it("Shift checks everything between, in both directions, and keeps the rest", () => {
    assert.deepEqual([...pick(new Set(["b"]), items, "d", "b")].sort(), ["b", "c", "d"]);
    assert.deepEqual([...pick(new Set(["d"]), items, "a", "c")].sort(), ["a", "b", "c", "d"]);
  });

  it("Shift is a plain click when the first file has left the page", () => {
    assert.deepEqual([...pick(new Set(), items, "c", "gone")], ["c"]);
    assert.deepEqual([...pick(new Set(), items, "c", null)], ["c"]);
  });

  it("only files still on the page stay checked", () => {
    assert.deepEqual([...picksOnPage(new Set(["a", "gone"]), items)!], ["a"]);
    assert.equal(picksOnPage(null, items), null);
  });
});
