import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { GalleryItem } from "../../api/types.ts";
import { selectionOnPage } from "../gallerySelection.ts";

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
