import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { jobKind, modelLabel } from "../modelLabels.ts";

const listed = [
  { value: "song_dit_fp16.safetensors", label: "Song v3.0", kind: "audio" },
  { value: "clip.safetensors", label: "Clip 2 (not installed)", kind: "video" },
  { value: "audiocpp:voice", label: "Voice 82M (audio.cpp)", kind: "audio", task: "tts" },
  { value: "audiocpp:tune", label: "Tune · Music (audio.cpp)", kind: "audio", task: "music" },
  { value: "figure.safetensors", label: "Figure", kind: "3d" },
];

describe("a job's model for people", () => {
  it("has the name the pages list it under, else a plain file name", () => {
    assert.equal(modelLabel("song_dit_fp16.safetensors", listed), "Song v3.0");
    assert.equal(modelLabel("clip.safetensors", listed), "Clip 2");
    assert.equal(modelLabel("audiocpp:voice", listed), "Voice 82M");
    assert.equal(modelLabel("models\\sub/other_fp8.safetensors", listed), "other_fp8");
    assert.equal(modelLabel(undefined), "");
  });

  it("says what it makes", () => {
    const kinds = listed.map((item) => jobKind(item.value, listed));
    assert.deepEqual(kinds, ["music", "video", "speech", "music", "3d"]);
    assert.equal(jobKind("mesh:decimate"), "3d");
    assert.equal(jobKind("unknown.safetensors", listed), "image");
  });
});
