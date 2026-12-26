import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";
import type { ModelConfigPayload } from "../../api/types.ts";
import { buildGenerationPayload } from "../requestBuilder.ts";
import {
  createDefaultDraft,
  deriveCapabilities,
  describeWays,
  getTemplateOptionValue,
  distinctNeeds,
  inputLabels,
  matchesWay,
  optionId,
  reconcileDraftOnModelChange,
  setTemplateOptionValue,
  templateValuesFromReplay,
  validateGeneration,
} from "../workspaceCapabilities.ts";

// Create's config for ZipVoice text to speech exactly as GET /model-config
// serialized it from the installed release: three settings exist both as a
// one-run override (audiocpp) and as the model default (audiocpp_session).
const config = JSON.parse(
  readFileSync(new URL("./fixtures/create-audiocpp-zipvoice-tts.json", import.meta.url), "utf8"),
) as ModelConfigPayload;
const options = config.templates?.options || [];
const control = (group: string, name: string) => {
  const opt = options.find((o) => o.name === name && o.targets[0]?.template === group);
  assert.ok(opt, `${group}.${name}`);
  return opt;
};
const run = control("audiocpp", "guidance_scale");
const model = control("audiocpp_session", "guidance_scale");

const draftWith = (templateValues: Record<string, Record<string, unknown>>) => ({
  ...createDefaultDraft(),
  checkpoint: config.checkpoint,
  prompt: "Hello there.",
  templateValues,
});
const caps = deriveCapabilities(config, "audio", "audiocpp", config.checkpoint);
const sent = (templateValues: Record<string, Record<string, unknown>>) =>
  buildGenerationPayload(draftWith(templateValues), caps, config).comfy_template_options;

describe("Create keeps same-name audio.cpp settings apart", () => {
  it("serializes both controls with their own identity and label", () => {
    assert.notEqual(optionId(run), optionId(model));
    assert.match(run.label, /this run/);
    assert.match(model.label, /model default/);
    const ids = options.map((o) => optionId(o));
    assert.equal(new Set(ids).size, ids.length);
  });

  it("sends a one-run override without touching the model default", () => {
    const values = setTemplateOptionValue({}, run, 2.5);
    assert.deepEqual(sent(values), { audiocpp: { guidance_scale: 2.5 } });
    assert.equal(getTemplateOptionValue(values, model), model.default);
  });

  it("sets, clears and restores each scope independently, including zero", () => {
    let values = setTemplateOptionValue({}, run, 0);
    values = setTemplateOptionValue(values, model, 3);
    assert.deepEqual(sent(values), {
      audiocpp: { guidance_scale: 0 },
      audiocpp_session: { guidance_scale: 3 },
    });
    values = setTemplateOptionValue(values, run, undefined);
    assert.deepEqual(sent(values), { audiocpp_session: { guidance_scale: 3 } });
    values = setTemplateOptionValue(values, run, 1);
    assert.deepEqual(sent(values), {
      audiocpp: { guidance_scale: 1 },
      audiocpp_session: { guidance_scale: 3 },
    });
  });

  it("restores both scopes from a reused file and keeps them on model reload", () => {
    const saved = {
      audiocpp: { guidance_scale: 0 },
      audiocpp_session: { guidance_scale: 3 },
      // A setting the model no longer has (an older file) is dropped on reload.
      gone_group: { old_setting: 1 },
    };
    const restored = templateValuesFromReplay(saved);
    assert.ok(restored);
    const { draft } = reconcileDraftOnModelChange(draftWith(restored), config);
    assert.deepEqual(draft.templateValues, {
      audiocpp: { guidance_scale: 0 },
      audiocpp_session: { guidance_scale: 3 },
    });
    assert.deepEqual(sent(draft.templateValues), {
      audiocpp: { guidance_scale: 0 },
      audiocpp_session: { guidance_scale: 3 },
    });
  });

  it("ignores malformed saved values", () => {
    assert.equal(templateValuesFromReplay(null), null);
    assert.equal(templateValuesFromReplay([1, 2]), null);
    assert.equal(templateValuesFromReplay({ guidance_scale: 3 }), null);
  });

  it("refuses a value the model rejects before submitting", () => {
    const issues = (values: Record<string, Record<string, unknown>>) =>
      validateGeneration(draftWith(values), caps, config).map((i) => i.message);
    const steps = control("audiocpp", "num_inference_steps");
    // ZipVoice's spec requires the reference transcript.
    const filled = { audiocpp: { reference_text: "Spoken words." } };
    assert.deepEqual(issues({}), ["Fill in the options marked *; this model needs them."]);
    assert.deepEqual(issues(filled), []);
    assert.ok(
      issues(setTemplateOptionValue(filled, steps, 2.5)).includes(
        "Some options have values this model does not accept; fix the ones marked in red.",
      ),
    );
  });
});

describe("ComfyUI media models that take one input or another", () => {
  // A model with an image-to-video and a video-to-video workflow, and none from a
  // prompt: one of the two is needed, never both.
  const either = { needs: [], accepts: ["image", "video"], ways: [["image"], ["video"]] };
  const optional = { needs: [], accepts: ["image"], ways: [[], ["image"]] };
  const both = {
    needs: ["image", "video"],
    accepts: ["image", "video"],
    ways: [["image", "video"]],
  };

  it("labels each case", () => {
    assert.deepEqual(inputLabels(either, true), ["Text prompt", "Needs one of these inputs"]);
    assert.deepEqual(inputLabels(optional, true), ["Text prompt", "Optional image"]);
    assert.deepEqual(inputLabels(both, false), ["Needs an image", "Needs a video"]);
    // What every model of a list needs tells none of them apart.
    const views = { needs: ["image"], needs_views: true };
    assert.deepEqual(distinctNeeds(both, [both, views]), ["Needs a video"]);
    assert.deepEqual(distinctNeeds(views, [both, views]).length, 1);
    assert.deepEqual(distinctNeeds(both, [both, optional]), ["Needs an image", "Needs a video"]);
    assert.equal(
      describeWays(either.ways, (w) => w),
      "Image / Video",
    );
    assert.equal(
      describeWays(optional.ways, (w) => w),
      "Prompt / Image",
    );
  });

  it("accepts only combinations a workflow exists for", () => {
    assert.equal(matchesWay(either.ways, ["image"]), true);
    assert.equal(matchesWay(either.ways, ["video"]), true);
    assert.equal(matchesWay(either.ways, []), false);
    assert.equal(matchesWay(either.ways, ["video", "image"]), false);
    assert.equal(matchesWay(both.ways, ["video", "image"]), true);
    assert.equal(matchesWay(undefined, ["image"]), true);
  });
});

describe("inputs only taken together with another", () => {
  it("says a control video needs a start image too", () => {
    const wan = {
      needs: [],
      accepts: ["image", "video"],
      ways: [[], ["image"], ["image", "video"]],
    };
    assert.deepEqual(inputLabels(wan, true), [
      "Text prompt",
      "Optional image",
      "Optional video (with an image)",
    ]);
  });
});
