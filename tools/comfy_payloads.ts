/**
 * Builds Create job payloads for ComfyUI template options with the frontend's own
 * code, for tools/comfy_coverage.py. Reads cases from a JSON file and writes, per
 * case, the payload, the options rebuilt from it (Gallery reuse and presets) and
 * any error.
 *
 *   node --experimental-strip-types tools/comfy_payloads.ts cases.json out.json
 *
 * A case: {id, workspace, config, values: [{group, key, value}], clear: [{group, key}]}.
 */
import { readFileSync, writeFileSync } from "node:fs";
import type { ModelConfigPayload, TemplateOptionItem } from "../frontend/src/api/types.ts";
import { buildGenerationPayload } from "../frontend/src/lib/requestBuilder.ts";
import {
  createDefaultDraft,
  deriveCapabilities,
  reconcileDraftOnModelChange,
  setTemplateOptionValue,
  templateValuesFromReplay,
  type WorkspaceId,
} from "../frontend/src/lib/workspaceCapabilities.ts";

interface Value {
  group: string;
  key: string;
  value?: unknown;
}
interface Case {
  id: string;
  workspace: WorkspaceId;
  config: ModelConfigPayload;
  values: Value[];
  clear: Value[];
}

const find = (options: TemplateOptionItem[], value: Value) =>
  options.find((opt) =>
    opt.targets.some((target) => target.template === value.group && target.key === value.key),
  );

const [, , input, output] = process.argv;
const cases = JSON.parse(readFileSync(input, "utf8")) as Case[];
const rows = cases.map((item) => {
  try {
    const config = item.config;
    const options = config.templates?.options || [];
    let templateValues: Record<string, Record<string, unknown>> = {};
    for (const value of item.values) {
      const opt = find(options, value);
      if (!opt) throw new Error(`no control for ${value.group}.${value.key}`);
      templateValues = setTemplateOptionValue(templateValues, opt, value.value);
    }
    for (const cleared of item.clear) {
      const opt = find(options, cleared);
      if (opt) templateValues = setTemplateOptionValue(templateValues, opt, undefined);
    }
    const draft = {
      ...createDefaultDraft(),
      checkpoint: config.checkpoint,
      prompt: "p",
      templateValues,
    };
    const caps = deriveCapabilities(config, item.workspace, "comfyui", config.checkpoint);
    const payload = buildGenerationPayload(draft, caps, config);
    const saved = templateValuesFromReplay(payload.comfy_template_options) || {};
    const restored = reconcileDraftOnModelChange(
      { ...createDefaultDraft(), checkpoint: config.checkpoint, templateValues: saved },
      config,
    ).draft;
    return {
      id: item.id,
      payload,
      roundtrip: buildGenerationPayload(restored, caps, config).comfy_template_options,
    };
  } catch (error) {
    return { id: item.id, error: String(error) };
  }
});
writeFileSync(output, JSON.stringify(rows));
