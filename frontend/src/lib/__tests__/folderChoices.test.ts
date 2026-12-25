import { test } from "node:test";
import assert from "node:assert/strict";
import { folderChange, lineButtons, type FolderGroup, type FolderLine } from "../folderChoices.ts";

const line = (media: string | null, value: string, origin: FolderLine["origin"]): FolderLine => ({
  key: media ? `path_loras_${media}` : "path_loras",
  media,
  value,
  path: value.replace("..", "D:/RF"),
  origin,
  exists: true,
});
const group = (lines: FolderLine[], more: Partial<FolderGroup> = {}): FolderGroup => ({
  key: "path_loras",
  by_media: true,
  several: true,
  values: ["../models/loras/"],
  changed: false,
  lines,
  ...more,
});
const own = "../models/images/loras/";

test("a folder changes for one media only", () => {
  const images = line("images", own, "default");
  const all = group([images, line("video", "../models/video/loras/", "default")]);
  assert.deepEqual(folderChange(all, images, { type: "change", folder: "E:/Loras" }), {
    key: "path_loras_images",
    value: ["E:/Loras"],
  });
  assert.deepEqual(folderChange(all, images, { type: "add", folder: "E:/Loras" }), {
    key: "path_loras_images",
    value: [own, "E:/Loras"],
  });
  assert.equal(folderChange(all, images, { type: "change", folder: images.path }), null);
  assert.deepEqual(lineButtons(all, images), {
    change: true,
    add: true,
    up: false,
    remove: false,
    reset: false,
  });
});

test("a second folder can go first, go away, or give the default back", () => {
  const first = line("images", own, "default");
  const second = line("images", "E:/Loras", "own");
  const two = group([first, second]);
  assert.deepEqual(folderChange(two, second, { type: "up" })?.value, ["E:/Loras", own]);
  assert.equal(folderChange(two, first, { type: "up" }), null);
  assert.deepEqual(folderChange(two, second, { type: "remove" })?.value, [own]);
  assert.equal(lineButtons(two, first).add, false);
  assert.equal(lineButtons(two, second).add, true);
  const alone = group([second]);
  assert.equal(lineButtons(alone, second).reset, true);
  assert.equal(folderChange(alone, second, { type: "reset" })?.value, null);
});

test("a folder for every media keeps working beside a choice for one", () => {
  const inside = line("images", "E:/All/images", "inside");
  const shared = line(null, "E:/All", "own");
  const all = group([inside, shared], { values: ["E:/All"], changed: true });
  assert.deepEqual(folderChange(all, inside, { type: "change", folder: "F:/Mine" }), {
    key: "path_loras_images",
    value: ["F:/Mine"],
  });
  assert.equal(lineButtons(all, inside).remove, false);
  assert.equal(folderChange(all, shared, { type: "reset" })?.key, "path_loras");
});

test("a setting with one folder is saved as one", () => {
  const outputs = { ...line(null, "../outputs/", "default"), key: "path_outputs" };
  const one = group([outputs], {
    key: "path_outputs",
    by_media: false,
    several: false,
    values: ["../outputs/"],
  });
  assert.deepEqual(folderChange(one, outputs, { type: "change", folder: "E:/Out" }), {
    key: "path_outputs",
    value: "E:/Out",
  });
  assert.equal(lineButtons(one, outputs).add, false);
});
