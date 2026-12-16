import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { ModelConfigPayload, TemplateOptionItem } from "../../api/types.ts";
import { nestUnderParents } from "../optionSections.ts";
import { buildGenerationPayload } from "../requestBuilder.ts";
import {
  applicableConfig,
  countSectionOverrides,
  createDefaultDraft,
  deriveCapabilities,
  reconcileDraftOnModelChange,
  routeDecision,
  routeIssue,
  unresolvedConfig,
  workflowInputsIssue,
} from "../workspaceCapabilities.ts";

const T2I = "image_krea2_turbo_t2i_int8";
const STYLE = "image_krea2_turbo_int8_image_style_reference";
const opt = (
  template: string,
  name: string,
  label: string,
  kind: TemplateOptionItem["kind"],
  value: unknown,
  extra: Partial<TemplateOptionItem> = {},
): TemplateOptionItem => ({
  name,
  label,
  kind,
  default: value,
  info: null,
  advanced: false,
  min: null,
  max: null,
  step: null,
  choices: [],
  multiline: false,
  targets: [{ template, key: name }],
  modes: [],
  ...extra,
});
const krea = () =>
  ({
    checkpoint: "krea2.safetensors",
    family: "Krea2",
    uses_cfg: true,
    family_flags: {},
    performance_choices: [],
    selected_performance: "",
    sampling: { rows: [] },
    resolutions: [],
    samplers: [],
    schedulers: [],
    templates: {
      picked: "",
      modes: ["Text to Image", "Image Edit"],
      mode_labels: ["Text to image", "Edit"],
      summary: "",
      workflows: [
        { value: "", label: "Automatic" },
        { value: T2I, label: "Text to image", images: 0 },
        { value: STYLE, label: "Style reference, 1 input images", images: 1 },
      ],
      options: [
        opt(T2I, "value_1", "Prompt enhance (Text to image)", "BOOLEAN", true),
        opt(T2I, "7.max_tokens", "LLM max token (Prompt enhance on) (Text to image)", "INT", 512, {
          requires_all: [{ template: T2I, key: "value_1", value: true }],
        }),
        opt(STYLE, "value", "Prompt enhance (Edit)", "BOOLEAN", false),
        opt(STYLE, "8.max_tokens", "LLM max token (Prompt enhance on) (Edit)", "INT", 512, {
          requires: [{ template: STYLE, key: "value", value: true }],
        }),
      ],
    },
  }) as unknown as ModelConfigPayload;

describe("Automatic shows, counts and sends only the workflow it will run", () => {
  const textOnly = { template: T2I, mode: "Text to image", reason: null };

  it("does not inherit options when the selected route has none", () => {
    const config = krea();
    config.templates.options = config.templates.options.slice(0, 2);
    const preview = { template: STYLE, mode: "Edit", reason: null };
    assert.deepEqual(applicableConfig(config, preview)?.templates.options, []);
    assert.deepEqual(applicableConfig(config, { ...textOnly, options: [] })?.templates.options, []);
  });

  it("uses routed options and ranges while keeping the model's other input choices", () => {
    const config = krea();
    config.media = {
      kind: "video",
      template: "default",
      length: null,
      frame_rate: null,
      inputs: ["positive"],
      from_image: true,
      from_prompt: true,
      ways: [[], ["image"]],
    };
    const options = [opt("alt", "scale", "Scale", "INT", 1)];
    const view = applicableConfig(config, {
      template: "alt",
      mode: null,
      reason: null,
      options,
      media_fields: {
        template: "alt",
        inputs: ["seed"],
        length: { default: 17 },
        frame_rate: null,
      },
    })!;
    assert.deepEqual(view.templates.options, options);
    assert.equal(view.media?.length?.default, 17);
    assert.deepEqual(view.media?.ways, config.media.ways);
    const caps = deriveCapabilities(view, "video", "comfyui");
    assert.equal(caps.supportsPrompt, false);
    assert.equal(caps.supportsSeed, true);
  });

  it("a text-only job keeps only the text workflow's settings, named without the mode", () => {
    const view = applicableConfig(krea(), textOnly)!;
    assert.deepEqual(
      view.templates.options.map((o) => o.label),
      ["Prompt enhance", "LLM max token (Prompt enhance on)"],
    );
    assert.equal(view.templates.active_mode, "Text to image");
  });

  it("an edit-only override set earlier is neither counted nor sent on a text job", () => {
    const draft = {
      ...createDefaultDraft(),
      checkpoint: "krea2.safetensors",
      prompt: "p",
      templateValues: { [STYLE]: { value: true, "8.max_tokens": 580 } },
    };
    const view = applicableConfig(krea(), textOnly)!;
    const caps = deriveCapabilities(view, "images", "comfyui", draft.checkpoint);
    assert.deepEqual(buildGenerationPayload(draft, caps, view).comfy_template_options, {});
    assert.equal(countSectionOverrides(draft, view).template, 0);
    // With a reference, the style workflow runs and the same values are sent.
    const styled = applicableConfig(krea(), { template: STYLE, mode: "Edit", reason: null })!;
    const styledCaps = deriveCapabilities(styled, "images", "comfyui", draft.checkpoint);
    assert.deepEqual(buildGenerationPayload(draft, styledCaps, styled).comfy_template_options, {
      [STYLE]: { value: true, "8.max_tokens": 580 },
    });
  });

  it("the inactive workflow's values survive a config update in the session", () => {
    const draft = {
      ...createDefaultDraft(),
      checkpoint: "krea2.safetensors",
      templateValues: { [STYLE]: { value: true }, gone_group: { x: 1 } },
    };
    const next = reconcileDraftOnModelChange(draft, krea()).draft;
    assert.deepEqual(next.templateValues[STYLE], { value: true });
    assert.equal(next.templateValues.gone_group, undefined);
  });

  it("an explicit workflow says which input it is missing", () => {
    const draft = { ...createDefaultDraft(), selectedWorkflow: STYLE };
    assert.equal(workflowInputsIssue(draft, krea())?.field, "workflowInputs");
    assert.equal(workflowInputsIssue({ ...draft, img2imgPath: "a.png" }, krea()), null);
    assert.equal(workflowInputsIssue({ ...draft, selectedWorkflow: T2I }, krea()), null);
  });

  it("a video or 3D model's start image is the workflow's input image", () => {
    const pixal = {
      ...krea(),
      media: { kind: "3d", from_image: true, needs: ["image"] },
    } as unknown as ReturnType<typeof krea>;
    const draft = { ...createDefaultDraft(), selectedWorkflow: STYLE };
    const missing = workflowInputsIssue(draft, pixal);
    assert.equal(missing?.field, "startImage");
    const start = { path: "D:/in/square.png", url: "/u/1" };
    assert.equal(workflowInputsIssue({ ...draft, startImage: start }, pixal), null);
    // An image model does not count a start image it never sends.
    assert.equal(
      workflowInputsIssue({ ...draft, startImage: start }, krea())?.field,
      "workflowInputs",
    );
  });

  it("dependent settings follow their switch, without repeating it", () => {
    const view = applicableConfig(krea(), textOnly)!;
    const nested = nestUnderParents(view.templates.options);
    assert.deepEqual(
      nested.map((o) => [o.label, o.depth]),
      [
        ["Prompt enhance", 0],
        ["LLM max token", 1],
      ],
    );
  });
});

describe("while Automatic's workflow is unknown", () => {
  it("nothing is offered before any workflow was confirmed", () => {
    const view = unresolvedConfig(krea(), null, "pending")!;
    assert.deepEqual(view.templates.options, []);
    assert.equal(view.templates.route_state, "pending");
  });
  it("the last confirmed workflow's settings show, marked unresolved", () => {
    const last = { template: T2I, mode: "Text to image", reason: null };
    const view = unresolvedConfig(krea(), last, "failed", "lookup failed")!;
    assert.deepEqual(
      view.templates.options.map((o) => o.targets[0].template),
      [T2I, T2I],
    );
    assert.equal(view.templates.route_state, "failed");
    assert.equal(view.templates.route_error, "lookup failed");
  });
  it("a failed lookup never sends another workflow's settings", () => {
    const draft = {
      ...createDefaultDraft(),
      checkpoint: "krea2.safetensors",
      prompt: "p",
      templateValues: { [STYLE]: { value: true, "8.max_tokens": 580 } },
    };
    const view = unresolvedConfig(krea(), null, "failed")!;
    const caps = deriveCapabilities(view, "images", "comfyui", draft.checkpoint);
    assert.deepEqual(buildGenerationPayload(draft, caps, view).comfy_template_options, {});
  });
});

describe("one decision for where Automatic stands", () => {
  const key = "k";
  it("separates nothing to decide, pending, failed, unresolved and chosen", () => {
    assert.deepEqual(routeDecision("", null), { state: "none" });
    assert.deepEqual(routeDecision(key, null), { state: "pending" });
    assert.deepEqual(routeDecision(key, { key: "older" }), { state: "pending" });
    assert.deepEqual(routeDecision(key, { key, error: "500" }), { state: "failed", reason: "500" });
    assert.deepEqual(
      routeDecision(key, { key, preview: { template: null, mode: null, reason: "add an image" } }),
      { state: "unresolved", reason: "add an image" },
    );
    // A workflow without a mode label is still a chosen workflow.
    assert.deepEqual(
      routeDecision(key, { key, preview: { template: T2I, mode: null, reason: null } }),
      { state: "ok" },
    );
  });
  it("an unresolved answer blocks Generate and points to the missing source", () => {
    const issue = routeIssue({
      state: "unresolved",
      reason: "this workflow starts from an image: add one",
    });
    assert.equal(issue?.field, "workflowInputs");
    assert.equal(issue?.vars?.reason, "this workflow starts from an image: add one");
    assert.equal(
      routeIssue({ state: "unresolved", reason: "no edit template" })?.field,
      "workflow",
    );
    assert.equal(routeIssue({ state: "ok" }), null);
    assert.equal(routeIssue({ state: "pending" }), null);
  });
  it("an unresolved answer offers none of the model's settings", () => {
    const draft = {
      ...createDefaultDraft(),
      checkpoint: "krea2.safetensors",
      prompt: "p",
      templateValues: { [STYLE]: { value: true }, [T2I]: { value_1: false } },
    };
    const view = unresolvedConfig(krea(), null, "unresolved", "add an image")!;
    const caps = deriveCapabilities(view, "images", "comfyui", draft.checkpoint);
    assert.deepEqual(view.templates.options, []);
    assert.deepEqual(buildGenerationPayload(draft, caps, view).comfy_template_options, {});
    assert.equal(countSectionOverrides(draft, view).template, 0);
  });
});
