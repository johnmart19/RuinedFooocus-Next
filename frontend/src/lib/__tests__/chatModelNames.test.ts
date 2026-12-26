import { test } from "node:test";
import assert from "node:assert/strict";
import {
  catalogueTitle,
  downloadSize,
  drafterTitles,
  fileTitle,
  plainModelName,
  projectorTitle,
} from "../chatModelNames.ts";

test("a model file reads without its ending, folder and part number", () => {
  assert.equal(
    fileTitle("D:\\models\\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"),
    "Qwen4-35B-A3B-UD-Q3_K_XL",
  );
});

test("a catalogue model's size stays with its name, the rest goes below it", () => {
  assert.deepEqual(catalogueTitle("GPT-OSS 20B", "MXFP4 · ~13 GiB VRAM · Tools"), {
    label: "GPT-OSS 20B (MXFP4)",
    detail: "~13 GiB VRAM · Tools",
  });
  assert.deepEqual(catalogueTitle("Mine", "Local"), { label: "Mine (Local)", detail: undefined });
});

test("drafters are named by their kind, and never two alike", () => {
  const files = [
    "mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
    "mtp-gemma-4-26B-A4B-it.gguf",
    "gemma4-26b-a4b-it-dflash-Q8_0.gguf",
    "gemma-4-26B-A4B-it-speculator.eagle3-Q8_0.gguf",
    "Qwen3.8-27B-DFlash2-Q4_K_M.gguf",
    "some-draft.gguf",
  ];
  assert.deepEqual(Object.values(drafterTitles(files)), [
    "MTP (Q8_0)",
    "MTP",
    "DFlash (Q8_0)",
    "EAGLE-3 (Q8_0)",
    "DFlash 2 (Q4_K_M)",
    "some-draft",
  ]);
  assert.deepEqual(Object.values(drafterTitles(["a-dflash-Q8_0.gguf", "b-dflash-Q8_0.gguf"])), [
    "a-dflash-Q8_0",
    "b-dflash-Q8_0",
  ]);
});

test("a projector is named by the model it reads pictures for", () => {
  assert.equal(projectorTitle("mmproj-Qwen3.5-9B-F16.gguf"), "Qwen3.5-9B (F16)");
  assert.equal(projectorTitle("mmproj-gemma-4-31B-it-QAT.gguf"), "gemma-4-31B-it-QAT");
  assert.equal(
    projectorTitle("llama-joycaption-beta-one-llava-mmproj-model-f16.gguf"),
    "llama-joycaption-beta-one-llava (f16)",
  );
  assert.equal(
    projectorTitle(
      "SmolVLM2-256M-Video-Instruct-GGUF-mmproj-SmolVLM2-256M-Video-Instruct-Q8_0.gguf",
    ),
    "SmolVLM2-256M-Video-Instruct (Q8_0)",
  );
  assert.equal(projectorTitle("mmproj-F16.gguf"), "mmproj-F16");
});

test("in a sentence a model is named without its quantization", () => {
  assert.equal(plainModelName("gemma 4 26B A4B it (UD-Q4_K_XL)"), "gemma 4 26B A4B it");
  assert.equal(plainModelName("MiniCPM-V-4_7-1B-Q4_K_M"), "MiniCPM-V-4_7-1B");
  assert.equal(plainModelName("GPT-OSS 20B (MXFP4)"), "GPT-OSS 20B");
  assert.equal(plainModelName("Florence-2"), "Florence-2");
});

test("the download size is read from a catalogue label", () => {
  assert.equal(downloadSize("Q4_K_M · ~4.3 GiB VRAM · Download (2.1 GB) · Vision"), "2.1 GB");
  assert.equal(downloadSize("Q8_0 · Download"), "");
});
