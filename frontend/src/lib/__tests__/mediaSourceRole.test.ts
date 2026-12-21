import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { firstMediaWorkflow, sourceRoleFor } from "../mediaSourceRole.ts";

describe("what the Editor's source is for", () => {
  it("names the voice to clone and the recording to analyse", () => {
    assert.equal(sourceRoleFor(["Voice Cloning"]).label, "Voice to clone");
    assert.ok(sourceRoleFor(["Voice Cloning"]).hint);
    assert.equal(sourceRoleFor(["Speech Recognition"]).label, "Recording to analyse");
    assert.equal(sourceRoleFor(["Audio Editing", "Audio"]).label, "Select or drop source media");
    assert.equal(sourceRoleFor(["Voice Activity"]).label, "Recording to analyse");
    assert.equal(sourceRoleFor([]).label, "Select or drop source media");
  });

  it("opens on an installed tool that makes this kind of media", () => {
    const vad = { tasks: ["Voice Activity"], makes: "text", installed: true };
    const asr = { tasks: ["Speech Recognition"], makes: "text", installed: true };
    const upscale = { tasks: ["Video Upscale"], makes: "video", installed: true };
    const edit = { tasks: ["Video Edit"], makes: "video", installed: false };
    assert.equal(firstMediaWorkflow([vad, asr, edit, upscale], "video"), upscale);
    assert.equal(firstMediaWorkflow([vad, asr, edit], "audio"), asr);
    assert.equal(firstMediaWorkflow([edit], "video"), edit);
    assert.equal(firstMediaWorkflow([], "video"), undefined);
  });
});
