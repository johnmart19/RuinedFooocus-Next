import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";
import { buildMediaWorkflowPayload, type MediaWorkflowSummary } from "../requestBuilder.ts";

// Rows exactly as GET /api/v1/editor/media-workflows?kind=audio serialized them.
const untargeted = JSON.parse(
  readFileSync(
    new URL("./fixtures/editor-audio-workflows-untargeted.json", import.meta.url),
    "utf8",
  ),
).workflows as MediaWorkflowSummary[];

const row = (template: string) => {
  const found = untargeted.find((item) => item.template === template);
  assert.ok(found, template);
  return found;
};

const inputs = (values: Record<string, unknown>) => ({
  sourceKind: "audio" as const,
  sourcePath: "D:/outputs/clip.wav",
  prompt: "Hello there.",
  negative: "",
  voiceRefPath: "D:/outputs/voice.wav",
  values,
});

describe("Editor workflow payloads from real serialized rows", () => {
  it("routes audio.cpp clone settings to the audiocpp group, keeping false and zero", () => {
    const clone = row("audiocpp:fish_drama3_small_iq3_xxs@clone");
    assert.ok(clone.options.length > 0);
    const payload = buildMediaWorkflowPayload(
      clone,
      inputs({
        reference_text: "Spoken words.",
        top_k: 0,
        encode_reference_only: false,
        temperature: 0.7,
      }),
    );
    assert.equal(payload.checkpoint, "audiocpp:fish_drama3_small_iq3_xxs@clone");
    assert.deepEqual(payload.comfy_template_options, {
      audiocpp: {
        reference_text: "Spoken words.",
        top_k: 0,
        encode_reference_only: false,
        temperature: 0.7,
      },
    });
  });

  it("sends only changed settings so each engine keeps its own defaults", () => {
    const asr = row("audiocpp:qwen3_asr_0_6b_q8_0@asr");
    assert.deepEqual(buildMediaWorkflowPayload(asr, inputs({})).comfy_template_options, {});
    assert.deepEqual(
      buildMediaWorkflowPayload(asr, inputs({ return_timestamps: true, language: "en" }))
        .comfy_template_options,
      { audiocpp: { return_timestamps: true, language: "en" } },
    );
  });

  it("routes a ComfyUI workflow's settings to its template id", () => {
    const ace = row("audio_ace_step_1_m2m_editing");
    const payload = buildMediaWorkflowPayload(ace, inputs({ "14.lyrics_strength": 0 }));
    assert.equal(payload.comfy_template, "audio_ace_step_1_m2m_editing");
    assert.equal(payload.comfy_as_is, true);
    assert.deepEqual(payload.comfy_template_options, {
      audio_ace_step_1_m2m_editing: { "14.lyrics_strength": 0 },
    });
  });

  it("builds a workflow without options", () => {
    const bare = { ...row("audiocpp:qwen3_asr_0_6b_q8_0@asr"), options: [] };
    assert.deepEqual(buildMediaWorkflowPayload(bare, inputs({})).comfy_template_options, {});
  });
});
