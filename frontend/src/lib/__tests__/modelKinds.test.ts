import { test } from "node:test";
import assert from "node:assert/strict";

import { kindChoices, kindLabel } from "../modelKinds.ts";

const of = (...kinds: string[]) => kinds.map((kind) => ({ kind }));

test("the type filter offers what is installed, with its count, and nothing else", () => {
  assert.deepEqual(kindChoices(of("loras", "vae", "checkpoints", "loras"), "3d"), [
    { value: "checkpoints", count: 1, label: "3D models" },
    { value: "loras", count: 2, label: "LoRAs" },
    { value: "vae", count: 1, label: "VAE" },
  ]);
  assert.deepEqual(kindChoices([], "images"), []);
});

test("audio.cpp's models have a type of their own, and an unknown type is not hidden", () => {
  const values = kindChoices(of("something_new", "audio_cpp"), "audio").map((k) => k.value);
  assert.deepEqual(values, ["audio_cpp", "something_new"]);
});

test("every type has a name on its card", () => {
  for (const kind of ["frame_interpolation", "chat_vision", "chat_speed", "tools"])
    assert.notEqual(kindLabel(kind, "chat"), kind);
});
