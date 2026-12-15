import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { sourceRoleFor } from "../mediaSourceRole.ts";

describe("what the Editor's source is for", () => {
  it("names the voice to clone and the recording to analyse", () => {
    assert.equal(sourceRoleFor(["Voice Cloning"]).label, "Voice to clone");
    assert.ok(sourceRoleFor(["Voice Cloning"]).hint);
    assert.equal(sourceRoleFor(["Speech Recognition"]).label, "Recording to analyse");
    assert.equal(sourceRoleFor(["Audio Editing", "Audio"]).label, "Select or drop source media");
    assert.equal(sourceRoleFor([]).label, "Select or drop source media");
  });
});
