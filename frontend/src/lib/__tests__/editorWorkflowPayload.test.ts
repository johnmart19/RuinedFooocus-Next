import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";
import {
  buildMediaWorkflowPayload,
  validateMediaWorkflow,
  type MediaWorkflowSummary,
} from "../requestBuilder.ts";
import { optionId } from "../workspaceCapabilities.ts";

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

const sortformer = JSON.parse(
  readFileSync(new URL("./fixtures/editor-audio-sortformer-diar.json", import.meta.url), "utf8"),
).workflows[0] as MediaWorkflowSummary;

const groupOf = (r: MediaWorkflowSummary) =>
  r.template.startsWith("audiocpp:") ? "audiocpp" : r.template;

/** Values keyed as the Editor keys them: by each control's identity. */
const named = (r: MediaWorkflowSummary, values: Record<string, unknown>) => {
  const out: Record<string, unknown> = {};
  for (const [name, value] of Object.entries(values)) {
    const opt = r.options.find((o) => o.name === name);
    assert.ok(opt, name);
    out[optionId(opt, groupOf(r))] = value;
  }
  return out;
};

/** The control of one scope ("audiocpp" or "audiocpp_session") by backend name. */
const control = (r: MediaWorkflowSummary, group: string, name: string) => {
  const opt = r.options.find((o) => o.name === name && o.targets[0]?.template === group);
  assert.ok(opt, `${group}.${name}`);
  return opt;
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
      inputs(
        named(clone, {
          reference_text: "Spoken words.",
          top_k: 0,
          encode_reference_only: false,
          temperature: 0.7,
        }),
      ),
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
      buildMediaWorkflowPayload(
        asr,
        inputs(named(asr, { return_timestamps: true, language: "en" })),
      ).comfy_template_options,
      { audiocpp: { return_timestamps: true, language: "en" } },
    );
  });

  it("routes a ComfyUI workflow's settings to its template id", () => {
    const ace = row("audio_ace_step_1_m2m_editing");
    const payload = buildMediaWorkflowPayload(ace, inputs(named(ace, { "14.lyrics_strength": 0 })));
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

  it("keeps a one-run override apart from the model default of the same name", () => {
    const run = control(sortformer, "audiocpp", "speaker_threshold");
    const model = control(sortformer, "audiocpp_session", "speaker_threshold");
    assert.notEqual(optionId(run), optionId(model));
    assert.match(run.label, /this run/);
    assert.match(model.label, /model default/);
    const opts = (values: Record<string, unknown>) =>
      buildMediaWorkflowPayload(sortformer, inputs(values)).comfy_template_options;
    // Only the request override: the session (and so the loaded model) is untouched.
    assert.deepEqual(opts({ [optionId(run)]: 0.45 }), { audiocpp: { speaker_threshold: 0.45 } });
    // Only the model default.
    assert.deepEqual(opts({ [optionId(model)]: 0.7 }), {
      audiocpp_session: { speaker_threshold: 0.7 },
    });
    // Both, independently, including zero.
    assert.deepEqual(opts({ [optionId(run)]: 0, [optionId(model)]: 0.7 }), {
      audiocpp: { speaker_threshold: 0 },
      audiocpp_session: { speaker_threshold: 0.7 },
    });
    // Clearing one keeps the other (a cleared control is removed, not sent).
    assert.deepEqual(opts({ [optionId(model)]: 0.7 }), {
      audiocpp_session: { speaker_threshold: 0.7 },
    });
  });

  it("gives every control of a row its own identity", () => {
    for (const r of [...untargeted, sortformer]) {
      const ids = r.options.map((o) => optionId(o, groupOf(r)));
      assert.equal(new Set(ids).size, ids.length, r.template);
    }
  });

  it("refuses values the model does not accept before sending", () => {
    const run = control(sortformer, "audiocpp", "speaker_threshold");
    const base = {
      sourceKind: "audio" as const,
      sourcePath: "D:/outputs/clip.wav",
      prompt: "",
      negative: "",
    };
    assert.equal(validateMediaWorkflow(sortformer, { ...base, values: {} }), null);
    assert.equal(
      validateMediaWorkflow(sortformer, { ...base, values: { [optionId(run)]: 1.5 } }),
      "Some options have values this model does not accept; fix the ones marked in red.",
    );
    assert.equal(
      validateMediaWorkflow(sortformer, { ...base, values: { [optionId(run)]: 0 } }),
      null,
    );
  });
});

describe("A required option that shows a default", () => {
  const option = { name: "language", label: "Language", required: true, targets: [] };
  const align = (value: unknown) =>
    ({
      ...untargeted[0],
      template: "audiocpp:aligner@align",
      prompt: true,
      voice_ref: false,
      images: 0,
      options: [{ ...option, default: value }],
    }) as unknown as MediaWorkflowSummary;

  it("counts as filled in and is sent", () => {
    assert.equal(validateMediaWorkflow(align("en"), inputs({})), null);
    const sent = buildMediaWorkflowPayload(align("en"), inputs({}));
    assert.deepEqual(sent.comfy_template_options, { audiocpp: { language: "en" } });
  });

  it("is still asked for when it shows nothing", () => {
    assert.match(String(validateMediaWorkflow(align(""), inputs({}))), /marked \*/);
  });
});
