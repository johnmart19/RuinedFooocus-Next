import assert from "node:assert/strict";
import { test } from "node:test";
import { runningDownload } from "../runningDownload.ts";

const list = [
  { filename: "vae.safetensors", status: "paused" as const },
  { filename: "sub/Model.safetensors", status: "downloading" as const },
  { filename: "done.safetensors", status: "completed" as const },
];

test("a model is downloading while its files are on their way, whatever folder they are in", () => {
  assert.equal(runningDownload(list, ["model.safetensors", "vae.safetensors"]), "downloading");
  assert.equal(runningDownload(list, ["done.safetensors", "vae.safetensors"]), "paused");
});

test("a part another model brings along leaves the Download button", () => {
  assert.equal(runningDownload(list, ["model.safetensors", "other.safetensors"]), null);
  assert.equal(runningDownload(list, [""]), null);
  assert.equal(runningDownload(list, []), null);
});

test("an ended download offers the button again", () => {
  for (const status of ["completed", "failed", "cancelled"] as const)
    assert.equal(runningDownload([{ filename: "a.gguf", status }], ["a.gguf"]), null);
});
