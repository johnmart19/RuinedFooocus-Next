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
  setTemplateOptionValue,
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
    const options = config.templates?.options || [];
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
    const draft = {
      ...createDefaultDraft(),
      checkpoint: config.checkpoint,
      prompt: "Hello there.",
      templateValues,
    };
    const caps = deriveCapabilities(config, "audio", "audiocpp", config.checkpoint);
    return {
      id: item.id,
      payload: buildGenerationPayload(draft, caps, config),
      messages: validateGeneration(draft, caps, config).map((issue) => issue.message),
    };
  } catch (error) {
    return { id: item.id, error: String(error) };
  }
});
writeFileSync(output, JSON.stringify(rows));
