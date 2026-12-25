import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { acceptsFile, carriesFiles, leavesThePage } from "../fileDrop.ts";

describe("file drops", () => {
  it("matches extensions, MIME wildcards and exact types", () => {
    assert.equal(acceptsFile("image/*", { name: "Ünïcode photo.PNG", type: "image/png" }), true);
    assert.equal(acceptsFile("image/*", { name: "song.mp3", type: "audio/mpeg" }), false);
    assert.equal(acceptsFile(".glb,.gltf", { name: "model.GLB", type: "" }), true);
    assert.equal(acceptsFile("audio/wav, .flac", { name: "a.flac", type: "" }), true);
    assert.equal(acceptsFile("audio/wav", { name: "a.wav", type: "audio/x-wav" }), false);
    assert.equal(acceptsFile("", { name: "anything.bin", type: "" }), true);
  });

  it("only file drags count", () => {
    assert.equal(carriesFiles(["Files"]), true);
    assert.equal(carriesFiles(["text/plain", "text/uri-list"]), false);
    assert.equal(carriesFiles(undefined), false);
  });

  it("a link from a browser may not replace the page", () => {
    const link = ["text/uri-list", "text/html"];
    const field = { closest: () => ({}) };
    const elsewhere = { closest: () => null };
    assert.equal(leavesThePage(link, elsewhere), true);
    assert.equal(leavesThePage(link, field), false);
    assert.equal(leavesThePage(["Files", ...link], elsewhere), false);
    assert.equal(leavesThePage(["text/plain"], elsewhere), false);
  });
});
