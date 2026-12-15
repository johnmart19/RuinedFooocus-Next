/**
 * Builds job payloads for ComfyUI template options with the frontend's own code,
 * for tools/comfy_coverage.py. Reads cases from a JSON file and writes, per case,
 * what the page sends and any error.
 *
 *   node --experimental-strip-types tools/comfy_payloads.ts cases.json out.json
 *
 * A case is one of:
 *   {id, place: "create", workspace, config, values: [{group, key, value}], clear: [...]}
 *     Create: the payload's comfy_template_options, the section badge count, and the
 *     options rebuilt from the saved ones (Gallery reuse, presets).
 *   {id, place: "editor", template, options, values: {name: value}}
 *     The image Editor's workflow panel: the values it sends (model_options).
 */
import { readFileSync, writeFileSync } from "node:fs";
import type { ModelConfigPayload, TemplateOptionItem } from "../frontend/src/api/types.ts";
import { buildGenerationPayload } from "../frontend/src/lib/requestBuilder.ts";
import { panelSelection, type PanelOption } from "../frontend/src/lib/workflowPanel.ts";
import {
  countSectionOverrides,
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
interface CreateCase {
  id: string;
  place: "create";
  workspace: WorkspaceId;
  config: ModelConfigPayload;
  values: Value[];
  clear: Value[];
}
interface EditorCase {
  id: string;
  place: "editor";
  template: string;
  options: PanelOption[];
  values: Record<string, unknown>;
}

const find = (options: TemplateOptionItem[], value: Value) =>
  options.find((opt) =>
    opt.targets.some((target) => target.template === value.group && target.key === value.key),
  );

function create(item: CreateCase) {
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
    sent: payload.comfy_template_options || {},
    counted: countSectionOverrides(draft, config).template,
    roundtrip: buildGenerationPayload(restored, caps, config).comfy_template_options || {},
  };
}

const [, , input, output] = process.argv;
const cases = JSON.parse(readFileSync(input, "utf8")) as Array<CreateCase | EditorCase>;
const rows = cases.map((item) => {
  try {
    if (item.place === "editor") {
      const { sent } = panelSelection(item.template, item.options, item.values);
      return { id: item.id, sent: Object.keys(sent).length ? { [item.template]: sent } : {} };
    }
    return { id: item.id, ...create(item) };
  } catch (error) {
    return { id: item.id, error: String(error) };
  }
});
writeFileSync(output, JSON.stringify(rows));
