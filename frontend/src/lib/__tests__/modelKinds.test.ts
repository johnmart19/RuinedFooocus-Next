import { test } from "node:test";
import assert from "node:assert/strict";

import { fileTitle, kindChoices, kindLabel, partChoices } from "../modelKinds.ts";

const of = (...kinds: string[]) => kinds.map((kind) => ({ kind }));

test("the type filter offers what is installed, with its count, and nothing else", () => {
  assert.deepEqual(kindChoices(of("loras", "vae", "checkpoints", "loras"), "3d"), [
    { value: "checkpoints", count: 1, label: "3D models" },
    { value: "loras", count: 2, label: "LoRAs" },
    { value: "vae", count: 1, label: "VAE" },
  ]);
  assert.deepEqual(kindChoices([], "images"), []);
});

test("a part offers the files that fit, and a chosen file that is gone stays in the list", () => {
  const files = [
    { name: "a.safetensors", compatibility: "compatible" },
    { name: "b.gguf", compatibility: "unknown" },
    { name: "c.safetensors", compatibility: "incompatible" },
  ];
  const same = (text: string) => text;
  assert.deepEqual(
    partChoices(files, "a.safetensors", same).map((choice) => choice.label),
    ["Automatic (default)", "a.safetensors", "b.gguf (untested)"],
  );
  assert.deepEqual(partChoices(files, "gone.safetensors", same)[1], {
    value: "gone.safetensors",
    label: "gone.safetensors (Missing)",
  });
});

test("audio.cpp's models have a type of their own, and an unknown type is not hidden", () => {
  const values = kindChoices(of("something_new", "audio_cpp"), "audio").map((k) => k.value);
  assert.deepEqual(values, ["audio_cpp", "something_new"]);
});

test("every type has a name on its card", () => {
  for (const kind of ["frame_interpolation", "chat_vision", "chat_speed", "tools"])
    assert.notEqual(kindLabel(kind, "chat"), kind);
});

test("a file's name keeps the underscores of its quantization", () => {
  assert.equal(fileTitle("gemma-4-26B-UD-Q4_K_XL.gguf", "chat"), "gemma-4-26B-UD-Q4_K_XL");
  assert.equal(fileTitle("Kokoro 82M Q8_0 GGUF", "audio_cpp"), "Kokoro 82M Q8_0 GGUF");
  assert.equal(fileTitle("wan2.2_vae.safetensors", "vae"), "wan2.2 vae");
});
