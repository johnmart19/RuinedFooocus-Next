/**
 * Builds Create and Editor job payloads for audio.cpp rows with the frontend's own
 * code, for tools/audiocpp_coverage.py. Reads cases from a JSON file and writes,
 * per case, the payload and the messages the page would show before submitting.
 *
 *   node --experimental-strip-types tools/audiocpp_payloads.ts cases.json out.json
 *
 * A case: {id, place: "create"|"editor", row|config, values: [{group, key, value}]}.
 * A value whose control the row does not have (a stale preset) is passed the way a
 * stale draft would hold it, so the builder must leave it out.
 */
import { readFileSync, writeFileSync } from "node:fs";
import type { ModelConfigPayload, TemplateOptionItem } from "../frontend/src/api/types.ts";
import {
  buildGenerationPayload,
  buildMediaWorkflowPayload,
  validateMediaWorkflow,
  type MediaWorkflowSummary,
} from "../frontend/src/lib/requestBuilder.ts";
import {
  createDefaultDraft,
  deriveCapabilities,
  optionId,
  reconcileDraftOnModelChange,
  setTemplateOptionValue,
  templateValuesFromReplay,
  validateGeneration,
} from "../frontend/src/lib/workspaceCapabilities.ts";

interface Value {
  group: string;
  key: string;
  value: unknown;
}
interface Case {
  id: string;
  place: "create" | "editor";
  row?: MediaWorkflowSummary;
  config?: ModelConfigPayload;
  values: Value[];
  /** Flow: values cleared after being set (the control emptied again). */
  clear?: Array<{ group: string; key: string }>;
  /** Flow: the draft held these values for this model, then switched to config. */
  fromConfig?: ModelConfigPayload;
}

const find = (options: TemplateOptionItem[], value: Value) =>
  options.find(
    (opt) => opt.targets[0]?.template === value.group && opt.targets[0]?.key === value.key,
  );

const [, , input, output] = process.argv;
const cases = JSON.parse(readFileSync(input, "utf8")) as Case[];
const rows = cases.map((item) => {
  try {
    if (item.place === "editor" && item.row) {
      const row = item.row;
      const values: Record<string, unknown> = {};
      for (const value of item.values) {
        const opt = find(row.options, value);
        values[opt ? optionId(opt, "audiocpp") : `stale:${value.group}:${value.key}`] = value.value;
      }
      for (const cleared of item.clear || []) {
        const opt = find(row.options, { ...cleared, value: undefined });
        if (opt) delete values[optionId(opt, "audiocpp")]; // as the Editor clears a control
      }
      const inputs = {
        sourceKind: "audio" as const,
        sourcePath: "D:/fixture/clip.wav",
        prompt: "Hello there.",
        negative: "",
        voiceRefPath: "D:/fixture/voice.wav",
        values,
      };
      return {
        id: item.id,
        payload: buildMediaWorkflowPayload(row, inputs),
        messages: [validateMediaWorkflow(row, inputs)].filter(Boolean),
      };
    }
    const config = item.config as ModelConfigPayload;
    // A switch flow fills the draft for the previous model, then changes model.
    const source = item.fromConfig || config;
    const options = source.templates?.options || [];
    let templateValues: Record<string, Record<string, unknown>> = {};
    for (const value of item.values) {
      const opt = find(options, value);
      templateValues = opt
        ? setTemplateOptionValue(templateValues, opt, value.value)
        : {
            ...templateValues,
            [value.group]: { ...(templateValues[value.group] || {}), [value.key]: value.value },
          };
    }
    for (const cleared of item.clear || []) {
      const opt = find(options, { ...cleared, value: undefined });
      if (opt) templateValues = setTemplateOptionValue(templateValues, opt, undefined);
    }
    let draft = {
      ...createDefaultDraft(),
      checkpoint: source.checkpoint,
      prompt: "Hello there.",
      templateValues,
    };
    if (item.fromConfig) {
      draft = {
        ...reconcileDraftOnModelChange(draft, config).draft,
        checkpoint: config.checkpoint,
      };
    }
    const caps = deriveCapabilities(config, "audio", "audiocpp", config.checkpoint);
    const payload = buildGenerationPayload(draft, caps, config);
    // Reuse: the saved options restored into a fresh draft, as Gallery reuse and
    // presets do, must build the same options again.
    const saved = templateValuesFromReplay(payload.comfy_template_options) || {};
    const restored = reconcileDraftOnModelChange(
      { ...createDefaultDraft(), checkpoint: config.checkpoint, templateValues: saved },
      config,
    ).draft;
    return {
      id: item.id,
      payload,
      messages: validateGeneration(draft, caps, config).map((issue) => issue.message),
      roundtrip: buildGenerationPayload(restored, caps, config).comfy_template_options,
    };
  } catch (error) {
    return { id: item.id, error: String(error) };
  }
});
writeFileSync(output, JSON.stringify(rows));
