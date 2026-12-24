import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { plainText, readableInfo } from "../optionInfo.ts";

describe("readable option descriptions", () => {
  it("leaves out command-line references and precedence rules", () => {
    const voice = readableInfo(
      "Built-in voice ID; structured voice input (CLI --voice-id) takes precedence.",
    );
    assert.equal(voice.short, "Built-in voice ID.");
    const language = readableInfo(
      "Language selection precedence: voice-style language, transcript language (CLI --language), request-option language, then voice prefix. Must match the first voice in a blend.",
    );
    assert.equal(language.short, "Must match the first voice in a blend.");
    assert.ok(language.full?.includes("precedence"));
  });

  it("says a developer's words in plain ones", () => {
    assert.equal(plainText("Built-in voice ID."), "Who speaks.");
    assert.equal(plainText("Create Video: codec"), "Video codec");
    assert.equal(plainText("Diffusion steps."), "Diffusion steps.");
  });

  it("drops limits and defaults the control already shows", () => {
    const speed = readableInfo(
      "Speech speed multiplier; default 1.0. Must be finite and positive.",
    );
    assert.equal(speed.short, "Speech speed multiplier; default 1.0.");
    assert.equal(
      readableInfo("Positive duration in seconds.").short,
      "Positive duration in seconds.",
    );
    assert.equal(readableInfo("Positive duration in seconds.").full, undefined);
  });

  it("keeps only the first useful sentence", () => {
    const info = readableInfo("Diffusion steps. Higher is slower. Default 8.");
    assert.equal(info.short, "Diffusion steps.");
    assert.equal(readableInfo("").short, "");
  });
});

import { nodeSections } from "../optionSections.ts";

describe("ComfyUI settings grouped by node", () => {
  it("lists two or more settings of one node under its name", () => {
    const sections = nodeSections([
      { label: "Snapback: blur" },
      { label: "Snapback: feather" },
      { label: "Rescale CFG: multiplier" },
    ]);
    assert.deepEqual(
      sections.map((s) => [s.title, s.items.map((i) => i.label)]),
      [
        ["Snapback", ["Blur", "Feather"]],
        ["", ["Rescale CFG: multiplier"]],
      ],
    );
  });

  it("does not end a hint inside brackets or after e.g.", () => {
    const text = "A budget for games (e.g. 15,000 for a small prop. More is slower). 0 keeps it.";
    assert.equal(
      readableInfo(text).short,
      "A budget for games (e.g. 15,000 for a small prop. More is slower).",
    );
    assert.equal(
      readableInfo("Use a short one, e.g. ten words. Then go.").short,
      "Use a short one, e.g. ten words.",
    );
  });
});
