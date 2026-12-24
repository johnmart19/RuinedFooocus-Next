import { test } from "node:test";
import assert from "node:assert/strict";

import { goalOf, goalsOf, mediaGoals, modelName } from "../mediaGoals.ts";

const row = (title: string, tasks: string[], makes: string, more = {}) => ({
  template: title.toLowerCase(),
  title,
  tasks,
  makes,
  installed: false,
  ...more,
});

test("a sound's workflows are found by what they do", () => {
  const goal = (title: string, tasks: string[], makes: string) =>
    goalOf(row(title, tasks, makes), "audio");
  assert.equal(goal("Whisper", ["Speech Recognition"], "text"), "listen");
  assert.equal(goal("ACE Step", ["Audio Editing", "Audio"], "audio"), "song");
  assert.equal(goal("YuE2", ["Music Cover"], "audio"), "song");
  assert.equal(goal("Wan Dancer: Music to Dance", ["Audio to Video"], "video"), "dance");
  assert.equal(goal("Wan2.2-S2V", ["Video", "Audio to Video"], "video"), "talk");
  assert.equal(goal("SAM Audio", ["Extract a Sound"], "audio"), "clean");
  // Also tagged Voice Cloning, but it makes a talking video.
  assert.equal(goal("LTX ID LoRA", ["Lip Sync", "Video", "Voice Cloning"], "video"), "talk");
  assert.equal(goal("Something new", ["Unheard of"], "audio"), "other");
});

test("a transcript with speakers is offered for both, speech detection has a goal of its own", () => {
  const speech = ["Speech Recognition"];
  assert.deepEqual(goalsOf(row("MOSS-Transcribe-Diarize", speech, "text"), "audio"), [
    "listen",
    "who",
  ]);
  assert.deepEqual(goalsOf(row("FireRed VAD", ["Voice Activity"], "text"), "video"), ["speech"]);
});

test("a video's workflows are found by what they do", () => {
  const goal = (tasks: string[], prompt = true) =>
    goalOf(row("x", tasks, "video", { prompt }), "video");
  assert.equal(goal(["Video Upscale", "4x"]), "sharper");
  assert.equal(goal(["Video Edit", "Inpainting"]), "remove");
  assert.equal(goal(["Video Edit"]), "change");
  assert.equal(goal(["ControlNet"], false), "maps");
  assert.equal(goal(["ControlNet"]), "restage");
  assert.equal(goal(["Video to Video", "Video"]), "restage");
});

test("only goals with a workflow are offered, and those audio.cpp could do", () => {
  const rows = [row("Upscale", ["Video Upscale"], "video", { installed: true })];
  assert.deepEqual(mediaGoals(rows, "video"), [
    { id: "sharper", label: "Make it larger and sharper", missing: false },
  ]);
  const audio = mediaGoals([row("Cover", ["Music Cover"], "audio")], "audio");
  assert.ok(audio.some((goal) => goal.id === "voice" && goal.missing));
  assert.ok(audio.some((goal) => goal.id === "song" && goal.missing));
  assert.ok(!audio.some((goal) => goal.id === "dance"));
});

test("each 3D tool is a goal of its own", () => {
  const rows = [
    row("UltraTex", ["3D", "3D Texturing"], "3d"),
    row("Inspect · Sculta", ["Mesh tools"], "text", { installed: true }),
  ];
  const labels = mediaGoals(rows, "3d").map((goal) => goal.label);
  assert.deepEqual(labels, ["Paint a new texture", "Inspect"]);
});

test("names leave out the engine and the file format", () => {
  assert.equal(modelName("Whisper large-v3 GGUF Q8_0 · audio.cpp"), "Whisper large-v3 Q8_0");
  assert.equal(modelName("Kokoro 82M Q8_0 GGUF (audio.cpp)"), "Kokoro 82M Q8_0");
});
