import { activeGuide, listedControlModel } from "./controlGuides.ts";
import { baseFamily } from "./draftLoras.ts";
import type { LoraPlace } from "./loraPresets.ts";
import type {
  BootstrapPayload,
  ChoiceOption,
  GuidanceField,
  MediaRange,
  MediaSettings,
  ModelConfigPayload,
  OptionVariant,
  TemplateOptionItem,
} from "../api/types.ts";
import {
  DEFAULT_CONTROL_OPTIONS,
  type ControlOptionsState,
  type MediaRef,
} from "../components/create/controlOptionsState.ts";
import {
  visible as isGuidanceVisible,
  type GuidanceValues,
} from "../components/create/guidanceValues.ts";
import {
  DEFAULT_SCHEDULED_LORA,
  type ScheduledLoraState,
} from "../components/create/scheduledLoraState.ts";

export type WorkspaceId = "images" | "video" | "3d" | "audio";
/** The two halves of Audio, each with its own draft. "audiocpp" is Speech (only audio.cpp
 * speaks); "comfyui" is Music & sound: ComfyUI's models and audio.cpp's musical ones. */
export type AudioEngine = "comfyui" | "audiocpp";
export type WorkspaceTask = "generate" | "process";

interface PresetSelection {
  path: string;
  name: string;
  url: string;
  /** What to reuse, as bits: 4 model, LoRAs and parts, 2 sampling, 1 size. */
  mode?: number;
}

interface GligenBox {
  text: string;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ValidationIssue {
  field: string;
  message: string;
  /** Values for the message's {placeholders}. */
  vars?: Record<string, string | number>;
}

export interface WorkspaceDraft {
  checkpoint: string;
  prompt: string;
  negativePrompt: string;
  selectedWorkflow: string;
  templateValues: Record<string, Record<string, unknown>>;
  /** The model family those values were set for; "" keeps them for any. */
  optionsFamily: string;
  performancePreset: string;
  aspectRatio: string;
  width: number;
  height: number;
  followSize: boolean;
  seed: number;
  randomSeed: boolean;
  imageNumber: number;
  selectedStyles: string[];
  autoNegative: boolean;
  /** One Button options while it writes a new prompt for every image. */
  randomPrompt: Record<string, unknown> | null;
  upscaler: string;
  upscaleTarget: string;
  upscaleFactor: string;
  hiresEnabled: boolean;
  /** Draw each face again at full size and blend it back. */
  faceDetail: boolean;
  /** The edges that meet, for a picture that repeats. */
  seamless: "" | "both" | "x" | "y";
  hiresScale: number;
  hiresUpscaler: string;
  hiresSteps: number;
  hiresDenoise: number;
  /** ``place``: the part of the picture it draws ("" is all of it), with its own ``prompt``.
   * ``own_clothes``: the character without its usual outfit. */
  selectedLoras: Array<{
    name: string;
    strength: number;
    /** Just added: RF's starting strength may still give way to the maker's. */
    starting?: boolean;
    place?: LoraPlace;
    prompt?: string;
    own_clothes?: boolean;
  }>;
  schedLora: ScheduledLoraState;
  /** A reused result's own text encoder and VAE, by slot; null: the automatic one. */
  imageComponentOverrides: Record<string, string | null>;
  modelRecipePath: string;
  clipLayerSource: "request" | "recipe";
  referenceImages: MediaRef[];
  img2imgPath: string;
  img2imgUrl: string | null;
  img2imgStrength: number;
  cnSelection: string;
  cnModel: string;
  cnStrength: number;
  cnStart: number;
  cnStop: number;
  controlRecipe: string;
  controlOpts: ControlOptionsState;
  refAdapterMode: string;
  refAdapterModel: string;
  refAdapterVision: string;
  refAdapterStrength: number;
  refAdapterImg: MediaRef | null;
  refinerModel: string;
  refinerSwitch: number;
  hypernetworkModel: string;
  hypernetworkStrength: number;
  gligenModel: string;
  gligenBoxes: GligenBox[];
  qwenLayerCount: number;
  layerSource: MediaRef | null;
  cfgGuidanceMode: string;
  samplingShift: string;
  pagScale: string;
  freeuV2: boolean;
  diffDiffusion: boolean;
  vaeTiled: boolean;
  imageResizeMode: string;
  guidanceValues: GuidanceValues;
  lcmSampler: boolean;
  outputFormat: string;
  outputBitDepth: string;
  outputColorSpace: string;
  outputCrf: number;
  savedSettings: PresetSelection | null;
  videoLength: number;
  videoFrameRate: number;
  /** Use the model's installed few-step LoRA (config.speed). */
  turbo: boolean;
  audioDuration: number;
  /** audio.cpp speech: play while it generates, where the model streams. */
  streamAudio: boolean;
  startImage: MediaRef | null;
  /** The picture the clip ends on; only together with a start image. */
  endImage: MediaRef | null;
  inputVideo: MediaRef | null;
  inputAudio: MediaRef | null;
  inputVoice: MediaRef | null;
  inputModel: MediaRef | null;
}

export interface DerivedCapabilities {
  workspace: WorkspaceId;
  audioEngine: AudioEngine;
  isAudioCpp: boolean;
  mediaKind: MediaSettings["kind"] | null;
  isImage: boolean;
  isConfigStale: boolean;
  supportsPrompt: boolean;
  supportsNegative: boolean;
  supportsStyles: boolean;
  supportsPromptTools: boolean;
  supportsBatchCount: boolean;
  supportsSeed: boolean;
  supportsSize: boolean;
  supportsSampling: boolean;
  supportsUsesCfg: boolean;
  supportsTiledVae: boolean;
  supportsSamplingShift: boolean;
  isLcmSampler: boolean;
  supportsMultipleRefs: boolean;
  supportsWorkflowTemplates: boolean;
  videoLengthRange: MediaRange | null;
  videoFrameRateRange: MediaRange | null;
  audioDurationRange: MediaRange | null;
  supportsMediaImage: boolean;
  requiresMediaImage: boolean;
  /** The model only makes a clip between two pictures. */
  requiresEndImage: boolean;
  supportsEndImage: boolean;
  supportsMediaVideo: boolean;
  requiresMediaVideo: boolean;
  requiresMediaAudio: boolean;
  supportsMediaAudio: boolean;
  supportsLoras: boolean;
  supportsScheduledLora: boolean;
  supportsUpscale: boolean;
  supportsHires: boolean;
  supportsSeamless: boolean;
  supportsControlNet: boolean;
  supportsReferenceAdapter: boolean;
  supportsGuidance: boolean;
  supportsRefiner: boolean;
  supportsGligenHypernetwork: boolean;
  supportsLayered: boolean;
  supportsOutputFormat: boolean;
  supportsYamlRecipe: boolean;
  supportsComponents: boolean;
  primaryTemplateOptions: TemplateOptionItem[];
  advancedTemplateOptions: TemplateOptionItem[];
  cfgGuidanceModes: string[];
  modelGuidanceFields: GuidanceField[];
}

export function createDefaultDraft(defaults?: Record<string, unknown> | null): WorkspaceDraft {
  const defs = defaults || {};
  return {
    checkpoint: "",
    prompt: "",
    negativePrompt: "",
    selectedWorkflow: "",
    templateValues: {},
    optionsFamily: "",
    performancePreset:
      typeof defs.performance === "string" && defs.performance
        ? defs.performance
        : "Model Defaults",
    aspectRatio:
      typeof defs.aspect_ratios_selection === "string" && defs.aspect_ratios_selection
        ? defs.aspect_ratios_selection
        : "1024x1024",
    width: typeof defs.custom_width === "number" ? defs.custom_width : 1024,
    height: typeof defs.custom_height === "number" ? defs.custom_height : 1024,
    followSize: true,
    seed: 0,
    randomSeed: true,
    imageNumber: typeof defs.image_number === "number" ? defs.image_number : 1,
    selectedStyles: [],
    autoNegative: false,
    randomPrompt: null,
    upscaler: typeof defs.automatic_upscale === "string" ? defs.automatic_upscale : "Off",
    upscaleTarget: "Generated image",
    upscaleFactor: "any",
    hiresEnabled: false,
    faceDetail: false,
    seamless: "",
    hiresScale: 1.5,
    hiresUpscaler: "Latent",
    hiresSteps: 20,
    hiresDenoise: 0.55,
    selectedLoras: [],
    schedLora: DEFAULT_SCHEDULED_LORA,
    imageComponentOverrides: {},
    modelRecipePath: "",
    clipLayerSource: "request",
    referenceImages: [],
    img2imgPath: "",
    img2imgUrl: null,
    img2imgStrength: 0.5,
    cnSelection: "None",
    cnModel: "",
    cnStrength: 1.0,
    cnStart: 0.0,
    cnStop: 1.0,
    controlRecipe: "ordinary",
    controlOpts: DEFAULT_CONTROL_OPTIONS,
    refAdapterMode: "none",
    refAdapterModel: "",
    refAdapterVision: "",
    refAdapterStrength: 0.8,
    refAdapterImg: null,
    refinerModel: "",
    refinerSwitch: 0.8,
    hypernetworkModel: "",
    hypernetworkStrength: 1.0,
    gligenModel: "",
    gligenBoxes: [{ text: "", x: 0, y: 0, width: 512, height: 512 }],
    qwenLayerCount: 4,
    layerSource: null,
    cfgGuidanceMode: "Off",
    samplingShift: "",
    pagScale: "",
    freeuV2: false,
    diffDiffusion: false,
    vaeTiled: false,
    imageResizeMode: "preserve",
    guidanceValues: {},
    lcmSampler: false,
    outputFormat:
      typeof defs.output_format === "string" && defs.output_format ? defs.output_format : "png",
    outputBitDepth: typeof defs.output_bit_depth === "string" ? defs.output_bit_depth : "",
    outputColorSpace: typeof defs.output_color_space === "string" ? defs.output_color_space : "",
    outputCrf: 18,
    savedSettings: null,
    videoLength: 0,
    videoFrameRate: 0,
    turbo: true,
    audioDuration: 0,
    streamAudio: true,
    startImage: null,
    endImage: null,
    inputVideo: null,
    inputAudio: null,
    inputVoice: null,
    inputModel: null,
  };
}

/** An audio.cpp model that makes music or sound effects, not speech. */
const makesMusic = (model: Pick<ChoiceOption, "value" | "task">) =>
  model.value.startsWith("audiocpp:") &&
  (["music", "sfx"].includes(model.task ?? "") || /@(music|sfx)$/.test(model.value));

export function classifyCheckpoint(
  checkpoint: string,
  bootstrap?: Pick<BootstrapPayload, "checkpoints"> | null,
): { workspace: WorkspaceId; audioEngine?: AudioEngine } {
  if (checkpoint.startsWith("audiocpp:")) {
    const listed = bootstrap?.checkpoints?.find((c) => c.value === checkpoint);
    const music = makesMusic(listed ?? { value: checkpoint });
    return { workspace: "audio", audioEngine: music ? "comfyui" : "audiocpp" };
  }
  const entry = bootstrap?.checkpoints?.find((c) => c.value === checkpoint);
  if (entry?.kind === "video") return { workspace: "video" };
  if (entry?.kind === "3d") return { workspace: "3d" };
  if (entry?.kind === "audio") return { workspace: "audio", audioEngine: "comfyui" };
  return { workspace: "images" };
}

/** Whether a model only changes something you give it: an edit model needs a picture, a
 * video upscaler a video. Those belong to the Edit and Process pages, not to Generate. */
export function needsOwnMedia(c: ChoiceOption): boolean {
  if (!c.kind || c.kind === "image") return Boolean(c.edit_only);
  if (c.from_prompt) return false;
  return c.ways?.length
    ? c.ways.every((way) => way.includes(c.kind!))
    : Boolean(c.needs?.includes(c.kind));
}

/** Whether an image model is on the disk, not only the default one Generate would fetch. */
export const hasImageModel = (checkpoints: ChoiceOption[] | undefined): boolean =>
  filterCheckpointsForWorkspace(checkpoints, "images", "comfyui").some(
    (c) => c.installed !== false,
  );

/** The Edit page's model list: edit models first, under their own heading. Making a new
 * background needs a model that draws from text, so it leaves them out. */
export function editorModels(
  checkpoints: ChoiceOption[] | undefined,
  withEditOnly = true,
): Array<{ value: string; label: string; group?: string }> {
  const all = filterCheckpointsForWorkspace(checkpoints, "images", "comfyui").filter(
    (c) => c.installed !== false,
  );
  const others = all.filter((c) => !c.edit_only);
  const editing = withEditOnly ? all.filter((c) => c.edit_only) : [];
  const row = (group: string) => (c: ChoiceOption) => ({
    value: c.value,
    label: c.label,
    ...(editing.length ? { group } : {}),
  });
  return [...editing.map(row("Edit models")), ...others.map(row("Image models"))];
}

/** The models a workspace's Generate page offers. */
export function generateModels(
  checkpoints: ChoiceOption[] | undefined,
  workspace: WorkspaceId,
  audioEngine: AudioEngine,
): ChoiceOption[] {
  return filterCheckpointsForWorkspace(checkpoints, workspace, audioEngine).filter(
    (c) => !needsOwnMedia(c),
  );
}

export function filterCheckpointsForWorkspace(
  checkpoints: ChoiceOption[] | undefined,
  workspace: WorkspaceId,
  audioEngine: AudioEngine,
): ChoiceOption[] {
  const list = checkpoints || [];
  if (workspace === "video") return list.filter((c) => c.kind === "video");
  if (workspace === "3d") return list.filter((c) => c.kind === "3d");
  if (workspace === "audio") {
    return audioEngine === "audiocpp"
      ? list.filter((c) => c.value.startsWith("audiocpp:") && !makesMusic(c))
      : list.filter(
          (c) => c.kind === "audio" && (makesMusic(c) || !c.value.startsWith("audiocpp:")),
        );
  }
  return list.filter((c) => !c.value.startsWith("audiocpp:") && (!c.kind || c.kind === "image"));
}

/**
 * A stable identity for one control: its scope and target keys, not its name.
 * Two controls may share a backend name (an audio.cpp request override and the
 * session default it overrides), and each must keep its own value. `group` is
 * used for a control that names no target.
 */
export function optionId(opt: TemplateOptionItem, group = ""): string {
  const targets = opt.targets?.length ? opt.targets : [{ template: group, key: opt.name }];
  return targets.map((target) => `${target.template}:${target.key}`).join("|");
}

export interface OptionGate {
  template: string;
  key: string;
  /** The state the control needs; without it, any set value but None/false. */
  value?: unknown;
}

const holds = (gate: OptionGate, read: (template: string, key: string) => unknown) => {
  const value = read(gate.template, gate.key);
  // A ComfyUI setting behind a switch or a choice: active while it has that value.
  if (gate.value !== undefined) return value !== undefined && String(value) === String(gate.value);
  return (
    value !== undefined && value !== null && value !== "" && value !== "None" && value !== false
  );
};

/**
 * True when a control applies now: one of ``requires`` holds (an adapter's
 * strength needs an adapter; a turbo-only setting needs Turbo on) and all of
 * ``requires_all`` hold (a setting a switch turns off; a choice's own input).
 * ``read`` gives a control's value by its target; use {@link effectiveReader} so
 * an untouched control counts as its default.
 */
export function isOptionActive(
  opt: { requires?: OptionGate[]; requires_all?: OptionGate[] },
  read: (template: string, key: string) => unknown,
): boolean {
  if (opt.requires?.length && !opt.requires.some((gate) => holds(gate, read))) return false;
  return (opt.requires_all || []).every((gate) => holds(gate, read));
}

/** Reads a draft's value for a target. */
const draftReader =
  (templateValues: Record<string, Record<string, unknown>>) => (template: string, key: string) =>
    templateValues[template]?.[key];

/**
 * A control's value as the run will see it: the value set for that target, else the
 * default of the control that has the target (a switch left alone is its default).
 * Explicit false, zero and empty values are kept.
 */
export function effectiveReader(
  options: Array<{
    default?: unknown;
    targets?: Array<{ template: string; key: string }>;
    variants?: OptionVariant[];
  }>,
  read: (template: string, key: string) => unknown,
): (template: string, key: string) => unknown {
  const owners = new Map<string, (typeof options)[number]>();
  for (const opt of options) {
    for (const target of opt.targets || []) {
      const id = `${target.template}\u0000${target.key}`;
      if (!owners.has(id)) owners.set(id, opt);
    }
  }
  const effective = (template: string, key: string, depth = 0): unknown => {
    const value = read(template, key);
    if (value !== undefined) return value;
    const opt = owners.get(`${template}\u0000${key}`);
    if (!opt) return undefined;
    // An input several choices bring defaults to the picked choice's default.
    if (opt.variants?.length && depth < 8) {
      const variant = opt.variants.find((v) =>
        v.when.every(
          (gate) => String(effective(gate.template, gate.key, depth + 1)) === String(gate.value),
        ),
      );
      if (variant && "default" in variant) return variant.default;
    }
    return opt.default;
  };
  return (template, key) => effective(template, key);
}

/** ``opt`` with the limits, step, choices and default of the choice now picked,
 * for an input several choices bring; unchanged otherwise. */
export function resolveVariant<T extends { variants?: OptionVariant[]; default?: unknown }>(
  opt: T,
  read: (template: string, key: string) => unknown,
): T {
  const variant = opt.variants?.find((v) =>
    v.when.every((gate) => String(read(gate.template, gate.key)) === String(gate.value)),
  );
  if (!variant) return opt;
  const { when: _when, ...limits } = variant;
  return { ...opt, ...limits };
}

/** The options that apply now, each with the picked choice's limits. */
export function shownOptions<
  T extends {
    variants?: OptionVariant[];
    default?: unknown;
    requires?: OptionGate[];
    requires_all?: OptionGate[];
  },
>(options: T[], read: (template: string, key: string) => unknown): T[] {
  return options.filter((opt) => isOptionActive(opt, read)).map((opt) => resolveVariant(opt, read));
}

/** The draft's effective reader for ``options``. */
export const activeReader = (
  options: TemplateOptionItem[],
  templateValues: Record<string, Record<string, unknown>>,
) => effectiveReader(options, draftReader(templateValues));

/** True when the value counts as filled in for a required control (false and 0 do). */
export function isFilled(value: unknown): boolean {
  if (value === undefined || value === null) return false;
  if (typeof value === "string") return value.trim() !== "";
  if (Array.isArray(value)) return value.length > 0;
  return true;
}

/** The value a required control shows before anyone touches it. It counts as filled in and
 * is sent: the model refuses the job without it, and the user already sees it chosen. */
export const shownDefault = (opt: { required?: boolean; default?: unknown }): unknown =>
  opt.required && isFilled(opt.default) ? opt.default : undefined;

export interface OptionProblem {
  message: string;
  vars?: Record<string, string | number>;
}

/**
 * Why a value does not fit its option (the same rules the backend checks before
 * queuing), or null. Unset values are fine: the engine's default applies.
 */
export function optionProblem(
  opt: {
    kind: string;
    min?: number | null;
    max?: number | null;
    exclusive_min?: boolean;
    choices?: Array<string | number>;
  },
  value: unknown,
): OptionProblem | null {
  if (value === undefined || value === null || value === "") return null;
  if (opt.kind === "INT" || opt.kind === "FLOAT") {
    if (typeof value !== "number" || !Number.isFinite(value))
      return { message: "Must be a number." };
    if (opt.kind === "INT" && !Number.isInteger(value))
      return { message: "Must be a whole number." };
    if (opt.min !== null && opt.min !== undefined) {
      if (opt.exclusive_min && value <= opt.min)
        return { message: "Must be greater than {min}.", vars: { min: opt.min } };
      if (value < opt.min) return { message: "Must be at least {min}.", vars: { min: opt.min } };
    }
    if (opt.max !== null && opt.max !== undefined && value > opt.max)
      return { message: "Must be at most {max}.", vars: { max: opt.max } };
    return null;
  }
  if (
    opt.kind === "COMBO" &&
    opt.choices?.length &&
    !opt.choices.map(String).includes(String(value))
  )
    return { message: "Pick one of the listed choices." };
  return null;
}

/** The message a run shows when any set option has a value its model rejects. */
export const OPTION_VALUES_MESSAGE =
  "Some options have values this model does not accept; fix the ones marked in red.";

/**
 * Saved option values (``comfy_template_options``) as a draft's template values:
 * ``{group: {key: value}}``. Anything else (a legacy flat map, a non-object) is
 * ignored so a malformed file can't fill the draft with junk.
 */
export function templateValuesFromReplay(
  saved: unknown,
): Record<string, Record<string, unknown>> | null {
  if (!saved || typeof saved !== "object" || Array.isArray(saved)) return null;
  const out: Record<string, Record<string, unknown>> = {};
  for (const [group, values] of Object.entries(saved as Record<string, unknown>)) {
    if (!values || typeof values !== "object" || Array.isArray(values)) continue;
    const kept: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(values as Record<string, unknown>)) {
      if (value !== undefined && value !== null) kept[key] = value;
    }
    if (Object.keys(kept).length) out[group] = kept;
  }
  return Object.keys(out).length ? out : null;
}

/** The workflow and option values a replay sets. A saved result (``from_result``)
 * is a complete job: its options replace the draft's, and a result saved with
 * none (or an older file without the field) ran on defaults, so the draft's
 * edits are cleared, and its workflow is Automatic unless one was saved. A plain
 * model pick (Models → Use in Create) only sets what it names. */
export function replayTemplatePatch(
  replay: Record<string, unknown>,
): Pick<Partial<WorkspaceDraft>, "selectedWorkflow" | "templateValues"> {
  const patch: Pick<Partial<WorkspaceDraft>, "selectedWorkflow" | "templateValues"> = {};
  const complete = replay.from_result === true;
  if (typeof replay.comfy_template === "string") patch.selectedWorkflow = replay.comfy_template;
  else if (complete) patch.selectedWorkflow = "";
  const saved = templateValuesFromReplay(replay.comfy_template_options);
  if (saved) patch.templateValues = saved;
  else if (complete) patch.templateValues = {};
  return patch;
}

export function getTemplateOptionValue(
  templateValues: Record<string, Record<string, unknown>>,
  opt: TemplateOptionItem,
): unknown {
  for (const target of opt.targets) {
    const val = templateValues[target.template]?.[target.key];
    if (val !== undefined) return val;
  }
  return opt.default;
}

/** Whether the workflow's Turbo or Lightning switch is on: it brings its own steps and CFG. */
export function turboIsOn(
  options: TemplateOptionItem[],
  templateValues: Record<string, Record<string, unknown>>,
): boolean {
  return options.some(
    (opt) =>
      opt.kind === "BOOLEAN" &&
      /turbo|lightning|few.?step/i.test(opt.label) &&
      getTemplateOptionValue(templateValues, opt) === true,
  );
}

/** The value the draft sets for an option, or undefined (the workflow's own). */
export function draftValueOf(
  templateValues: Record<string, Record<string, unknown>>,
  opt: { targets: Array<{ template: string; key: string }> },
): unknown {
  return opt.targets
    .map((target) => templateValues[target.template]?.[target.key])
    .find((value) => value !== undefined);
}

export function setTemplateOptionValue(
  templateValues: Record<string, Record<string, unknown>>,
  opt: TemplateOptionItem,
  newValue: unknown,
): Record<string, Record<string, unknown>> {
  const next = { ...templateValues };
  for (const target of opt.targets) {
    const group = { ...(next[target.template] || {}), [target.key]: newValue };
    // Undefined resets: the engine's default applies again.
    if (newValue === undefined) delete group[target.key];
    next[target.template] = group;
  }
  return next;
}

function fitsKind(opt: TemplateOptionItem, value: unknown): boolean {
  switch (opt.kind) {
    case "INT":
    case "FLOAT":
      return typeof value === "number";
    case "BOOLEAN":
      return typeof value === "boolean";
    case "FILE":
      return typeof value === "string" || Array.isArray(value);
    case "BOX":
    case "CURVE":
      return !!value && typeof value === "object" && !Array.isArray(value);
    case "BOXES":
    case "COLORS":
      return Array.isArray(value);
    default:
      return typeof value === "string" || typeof value === "number";
  }
}

function clampNumericOption(value: number, min: number | null, max: number | null): number {
  let out = value;
  if (min !== null && Number.isFinite(min) && out < min) out = min;
  if (max !== null && Number.isFinite(max) && out > max) out = max;
  return out;
}

const SAMPLING_INPUTS = ["steps", "cfg", "sampler_name", "scheduler"];

const NEEDS_LABELS: Record<string, string> = {
  image: "Needs an image",
  video: "Needs a video",
  audio: "Needs audio",
};
export const NEEDS_VIEWS = "Needs one picture with front, side and back views";
const OPTIONAL_LABELS: Record<string, string> = {
  image: "Optional image",
  video: "Optional video",
  audio: "Optional audio",
};

const KIND_WORDS: Record<string, string> = { image: "Image", video: "Video", audio: "Audio" };

type MediaEntry =
  | { needs?: string[]; accepts?: string[]; ways?: string[][]; needs_views?: boolean }
  | null
  | undefined;
/** What a needed input is called; some 3D models build from several sides of a character. */
const needLabel = (entry: MediaEntry, kind: string) =>
  kind === "image" && entry?.needs_views ? NEEDS_VIEWS : NEEDS_LABELS[kind];

/**
 * Inputs one of which a model needs when no workflow runs from a prompt and none
 * is shared by all of them (an image-to-video and a video-to-video workflow).
 */
function oneOfKinds(entry: MediaEntry): string[] {
  const ways = entry?.ways ?? [];
  if (!ways.length || ways.some((way) => way.length === 0) || (entry?.needs ?? []).length)
    return [];
  return [...new Set(ways.flat())].sort();
}

/** English labels (for t()) of what a video, audio or 3D model works from. */
export function inputLabels(entry: MediaEntry, takesPrompt: boolean): string[] {
  const needs = entry?.needs ?? [];
  const oneOf = oneOfKinds(entry);
  const labels = takesPrompt ? ["Text prompt"] : [];
  for (const kind of needs) if (needLabel(entry, kind)) labels.push(needLabel(entry, kind));
  if (oneOf.length) {
    labels.push("Needs one of these inputs");
    return labels;
  }
  for (const kind of entry?.accepts ?? []) {
    if (needs.includes(kind) || !OPTIONAL_LABELS[kind]) continue;
    const partner = partnerOf(entry, kind);
    labels.push(
      partner
        ? (OPTIONAL_WITH[`${kind}+${partner}`] ?? OPTIONAL_LABELS[kind])
        : OPTIONAL_LABELS[kind],
    );
  }
  return labels;
}

/** The input an optional one is only ever taken together with (Wan 2.2's control
 * video needs a start image too), or undefined. */
function partnerOf(entry: MediaEntry, kind: string): string | undefined {
  const needs = entry?.needs ?? [];
  const ways = (entry?.ways ?? []).filter((way) => way.includes(kind));
  if (!ways.length) return undefined;
  return ["image", "video", "audio"].find(
    (other) => other !== kind && !needs.includes(other) && ways.every((w) => w.includes(other)),
  );
}

const FIELD_HINT_WITH: Record<string, string> = {
  image: "Optional; used only together with a start image.",
  video: "Optional; used only together with an input video.",
  audio: "Optional; used only together with input audio.",
};

/** English hint (for t()) under a media input: whether the model needs it, takes
 * it alone, or only together with another input. Null for a required input
 * (its Required badge says so). */
export function inputFieldHint(entry: MediaEntry, kind: string): string | null {
  if ((entry?.needs ?? []).includes(kind)) return null;
  if (oneOfKinds(entry).includes(kind)) return "One of the inputs this model needs.";
  const partner = partnerOf(entry, kind);
  if (partner) return FIELD_HINT_WITH[partner] ?? "Optional.";
  return "Optional.";
}

/** Whether the end image applies now: the model takes one and there is a start image. */
export const takesEndImage = (
  caps: Pick<DerivedCapabilities, "supportsEndImage">,
  draft: Pick<WorkspaceDraft, "startImage">,
): boolean => caps.supportsEndImage && Boolean(draft.startImage);

const OPTIONAL_WITH: Record<string, string> = {
  "video+image": "Optional video (with an image)",
  "audio+image": "Optional audio (with an image)",
  "image+video": "Optional image (with a video)",
  "image+audio": "Optional image (with audio)",
  "audio+video": "Optional audio (with a video)",
  "video+audio": "Optional video (with audio)",
};

/** English labels of the input media a model always needs, for its name in a list. */
export function needsLabels(entry: MediaEntry): string[] {
  const labels = (entry?.needs ?? []).map((kind) => needLabel(entry, kind)).filter(Boolean);
  if (oneOfKinds(entry).length) labels.push("Needs one of these inputs");
  return labels;
}

/** "Image / Video + Audio": the input combinations a model runs from, for messages. */
export function describeWays(ways: string[][], word: (text: string) => string): string {
  return ways
    .map((way) =>
      way.length ? way.map((kind) => word(KIND_WORDS[kind] || kind)).join(" + ") : word("Prompt"),
    )
    .join(" / ");
}

/** True when the inputs given match a combination one of the model's workflows takes. */
export function matchesWay(ways: string[][] | undefined, given: string[]): boolean {
  if (!ways?.length) return true;
  const key = [...given].sort().join("+");
  return ways.some((way) => [...way].sort().join("+") === key);
}

/** At CFG 1 (FLUX.2 Klein, distilled models) ComfyUI never looks at the negative prompt. */
export const withoutCfg = (config: Pick<ModelConfigPayload, "sampling"> | null): boolean =>
  Number(config?.sampling?.rows?.find((row) => row.key === "cfg")?.value ?? 0) === 1;

export function deriveCapabilities(
  config: ModelConfigPayload | null,
  workspace: WorkspaceId,
  audioEngine: AudioEngine,
  expectedCheckpoint?: string,
): DerivedCapabilities {
  const isConfigStale = Boolean(
    expectedCheckpoint && config && config.checkpoint !== expectedCheckpoint,
  );
  const activeConfig = isConfigStale ? null : config;
  const isAudioCpp =
    (workspace === "audio" && audioEngine === "audiocpp") ||
    Boolean(activeConfig?.checkpoint?.startsWith("audiocpp:")) ||
    Boolean(expectedCheckpoint?.startsWith("audiocpp:"));

  const media = activeConfig?.media ?? null;
  const isImageWorkspace = workspace === "images";
  const mediaKind = media?.kind ?? null;
  const isImage = !isAudioCpp && !media && workspace === "images";
  const inputs = media?.inputs;

  const hasInput = (key: string) => !inputs || inputs.includes(key);
  // Inpaint and outpaint run from Edit & Inpaint, whose workflows list their own
  // options, so Generate hides options that only those templates use.
  const editOnlyModes = new Set(["Inpainting", "Outpainting"]);
  const options = (activeConfig?.templates?.options || []).filter(
    (o) => !(isImageWorkspace && o.modes?.length && o.modes.every((m) => editOnlyModes.has(m))),
  );

  return {
    workspace,
    audioEngine,
    isAudioCpp,
    mediaKind,
    isImage,
    isConfigStale,
    // A video, audio or 3D model takes a prompt when its workflow has one, even
    // when it also needs input media (Wan Fun Control, character replacement).
    supportsPrompt: media
      ? inputs
        ? inputs.includes("positive")
        : Boolean(media.from_prompt)
      : true,
    supportsNegative:
      !isAudioCpp &&
      !withoutCfg(activeConfig) &&
      (!media ? activeConfig?.uses_cfg !== false : hasInput("negative")),
    supportsStyles: isImage,
    supportsPromptTools: isImage,
    supportsBatchCount: isImage,
    supportsSeed: activeConfig ? (media ? hasInput("seed") : true) : true,
    supportsSize:
      !isAudioCpp &&
      (media
        ? media.kind !== "audio" && Boolean(inputs?.includes("width") && inputs?.includes("height"))
        : workspace === "images"),
    // A media workflow without a sampler (character replacement) has no sampling.
    supportsSampling:
      !isAudioCpp &&
      (!media || !inputs || SAMPLING_INPUTS.some((key) => inputs.includes(key))) &&
      ((activeConfig?.sampling?.rows?.length ?? 0) > 0 ||
        (activeConfig?.performance_choices?.length ?? 0) > 0),
    supportsUsesCfg: Boolean(activeConfig?.uses_cfg) && (!media || hasInput("cfg")),
    supportsTiledVae: isImage && !activeConfig?.pixel_space,
    supportsSamplingShift: isImage && activeConfig?.image_guidance?.sampling_shift !== false,
    isLcmSampler: Boolean(
      activeConfig?.sampling?.rows?.some((r) => r.key === "sampler_name" && r.value === "lcm"),
    ),
    supportsMultipleRefs: isImage && Boolean(activeConfig?.image_guidance?.multiple_refs),
    supportsWorkflowTemplates: !isAudioCpp && (activeConfig?.templates?.workflows?.length ?? 0) > 1,
    videoLengthRange: media?.length ?? null,
    videoFrameRateRange: media?.frame_rate ?? null,
    audioDurationRange: media?.duration ?? null,
    supportsMediaImage: Boolean(media?.from_image),
    requiresMediaImage: media?.needs
      ? media.needs.includes("image")
      : Boolean(
          media?.from_image && !media?.from_prompt && !media?.from_video && !media?.from_audio,
        ),
    supportsEndImage: Boolean(media?.from_image) && media?.end_image === true,
    requiresEndImage: Boolean(media?.from_image) && media?.needs_end_image === true,
    supportsMediaVideo: Boolean(media?.from_video),
    requiresMediaVideo: media?.needs
      ? media.needs.includes("video")
      : Boolean(media?.from_video && !media?.from_prompt && !media?.from_image),
    requiresMediaAudio: Boolean(media?.needs?.includes("audio")),
    supportsMediaAudio: Boolean(media?.from_audio),
    supportsLoras: isImage,
    supportsScheduledLora: isImage && Boolean(activeConfig?.lora_hooks?.model),
    supportsUpscale: isImage,
    supportsHires:
      isImage && !activeConfig?.pixel_space && (activeConfig?.hires_upscalers?.length ?? 0) > 0,
    supportsSeamless: isImage && Boolean(activeConfig?.seamless),
    supportsControlNet: isImage,
    supportsReferenceAdapter:
      isImage &&
      ((activeConfig?.reference_adapter?.modes?.length ?? 0) > 1 ||
        Boolean(activeConfig?.image_guidance?.multiple_refs)),
    supportsGuidance: isImage,
    supportsRefiner:
      isImage && Boolean(activeConfig?.is_sdxl) && (activeConfig?.refiner_models?.length ?? 0) > 0,
    supportsGligenHypernetwork:
      isImage && Boolean(activeConfig?.family_flags?.supports_gligen_hypernetwork),
    supportsLayered: isImage && Boolean(activeConfig?.is_layered),
    supportsOutputFormat: isImage && Boolean(activeConfig?.output_formats),
    supportsYamlRecipe: isImage && Boolean(activeConfig?.supports_yaml_recipe),
    supportsComponents: !isAudioCpp && (activeConfig?.components?.rows?.length ?? 0) > 0,
    primaryTemplateOptions: options.filter((o) => !o.advanced),
    advancedTemplateOptions: options.filter((o) => o.advanced),
    cfgGuidanceModes: activeConfig?.family_flags?.cfg_guidance_modes || ["Off"],
    modelGuidanceFields: (activeConfig?.guidance_fields || []).filter((f) =>
      isGuidanceVisible(f, activeConfig?.guidance_fields || [], {}),
    ),
  };
}

/** Which workflow a Create job would run (POST /generation/route). */
export interface RoutePreview {
  template: string | null;
  mode: string | null;
  reason: string | null;
  options?: TemplateOptionItem[];
  media_fields?: Pick<
    MediaSettings,
    "template" | "inputs" | "length" | "frame_rate" | "duration"
  > | null;
  sampling?: ModelConfigPayload["sampling"];
}

/**
 * The config as the page shows it for the workflow Automatic will run: only
 * that workflow's settings (shown, validated, counted and sent), each written
 * only to it, without the mode in its name. Settings of the other workflows
 * stay in the draft for when the inputs change back. Unchanged when no
 * workflow is known or the model has one.
 */
export function applicableConfig(
  config: ModelConfigPayload | null,
  route: RoutePreview | null,
): ModelConfigPayload | null {
  if (!config || !route?.template) return config;
  const template = route.template;
  if (route.options) {
    return {
      ...config,
      sampling: route.sampling ?? config.sampling,
      media:
        config.media && route.media_fields
          ? { ...config.media, ...route.media_fields }
          : config.media,
      templates: {
        ...config.templates,
        options: route.options,
        ...(route.mode ? { active_mode: route.mode } : {}),
      },
    };
  }
  const options = config.templates?.options || [];
  const templates = new Set(options.flatMap((opt) => opt.targets.map((t) => t.template)));
  if (templates.size < 2 && templates.has(template)) {
    return route.mode
      ? { ...config, templates: { ...config.templates, active_mode: route.mode } }
      : config;
  }
  const modes = config.templates.mode_labels || [];
  const kept = options
    .filter((opt) => opt.targets.some((t) => t.template === template))
    .map((opt) => {
      let label = opt.label;
      for (const mode of modes) {
        if (label.endsWith(` (${mode})`)) label = label.slice(0, -(mode.length + 3));
      }
      return { ...opt, label, targets: opt.targets.filter((t) => t.template === template) };
    });
  return {
    ...config,
    templates: {
      ...config.templates,
      options: kept,
      ...(route.mode ? { active_mode: route.mode } : {}),
    },
  };
}

/**
 * The config while Automatic's workflow is not known for the current inputs:
 * the last confirmed workflow's settings when there is one (shown but not
 * interactive), else none, so nothing of another workflow can be set or sent.
 */
export function unresolvedConfig(
  config: ModelConfigPayload | null,
  lastConfirmed: RoutePreview | null,
  state: "pending" | "failed" | "unresolved",
  error?: string,
): ModelConfigPayload | null {
  if (!config) return config;
  const shown = lastConfirmed ? applicableConfig(config, lastConfirmed)! : config;
  return {
    ...shown,
    templates: {
      ...shown.templates,
      options: lastConfirmed ? shown.templates.options : [],
      route_state: state,
      ...(error ? { route_error: error } : {}),
    },
  };
}

/** The issue that blocks Generate while Automatic's workflow is unknown. */
export const ROUTE_FAILED_MESSAGE =
  "Couldn't work out which workflow Automatic runs. Retry, or pick a workflow.";
/** Automatic answered, but no workflow of the model can run these inputs. */
export const ROUTE_UNRESOLVED_MESSAGE = "Automatic can't run these inputs: {reason}";

export type RouteState = "none" | "ok" | "pending" | "failed" | "unresolved";

/**
 * Where Automatic stands for the current inputs, one decision for what the page
 * shows, checks, counts and sends: nothing to decide (a picked workflow or a
 * model with one), still asking, the lookup failed, answered without a workflow
 * (with the server's reason), or a workflow chosen.
 */
export function routeDecision(
  routeKey: string,
  route: { key: string; preview?: RoutePreview; error?: string } | null,
): { state: RouteState; reason?: string } {
  if (!routeKey) return { state: "none" };
  if (!route || route.key !== routeKey) return { state: "pending" };
  if (!route.preview) return { state: "failed", reason: route.error };
  if (!route.preview.template) {
    return { state: "unresolved", reason: route.preview.reason || undefined };
  }
  return { state: "ok" };
}

/** The issue a route decision raises against Generate, if any. */
const READS_REFERENCES = ["Image Edit", "Style Reference"];
/** Whether one of the model's workflows looks at reference images. */
export const readsReferences = (config: ModelConfigPayload | null): boolean =>
  (config?.templates?.modes ?? []).some((mode) => READS_REFERENCES.includes(mode));
export const NO_REFERENCES =
  "This model can't read reference images. Choose one that edits pictures, such as FLUX.2 Klein, or add the picture under Image to image.";

export function routeIssue(decision: {
  state: RouteState;
  reason?: string;
}): ValidationIssue | null {
  if (decision.state === "failed") return { field: "workflow", message: ROUTE_FAILED_MESSAGE };
  if (decision.state === "unresolved") {
    // A missing source takes the user to it; anything else to the workflow picker.
    const field = /\b(image|source|reference|picture)\b/i.test(decision.reason || "")
      ? "workflowInputs"
      : "workflow";
    return {
      field,
      message: ROUTE_UNRESOLVED_MESSAGE,
      vars: { reason: decision.reason || "no workflow fits" },
    };
  }
  return null;
}

/** What an explicitly picked workflow is missing: it reads input images the
 * draft does not have. The input image and reference images count, and on a
 * video or 3D model the start image (the job binds it to the workflow's image). */
export function workflowInputsIssue(
  draft: Pick<WorkspaceDraft, "selectedWorkflow" | "img2imgPath" | "referenceImages"> &
    Partial<Pick<WorkspaceDraft, "startImage">>,
  config: ModelConfigPayload | null,
): ValidationIssue | null {
  if (!draft.selectedWorkflow || !config) return null;
  const picked = config.templates?.workflows?.find((w) => w.value === draft.selectedWorkflow);
  const needed = picked?.images || 0;
  const media = Boolean(config.media?.from_image);
  const given =
    (draft.img2imgPath ? 1 : 0) +
    draft.referenceImages.length +
    (media && draft.startImage ? 1 : 0);
  if (needed <= given) return null;
  if (media)
    return { field: "startImage", message: "This workflow needs an input image: add one above." };
  return {
    field: "workflowInputs",
    message:
      needed === 1
        ? "This workflow needs an input image: add one under Image to image."
        : "This workflow needs more input images: add an input image and reference images.",
  };
}

/** Whether a model config still belongs to the draft: same checkpoint, and
 * options built for the workflow the draft has selected. A response for an
 * earlier pick (a sampling edit that returned after the workflow or model
 * changed) must not replace the current options. */
export function configFitsDraft(
  config: Pick<ModelConfigPayload, "checkpoint" | "templates">,
  draft: Pick<WorkspaceDraft, "checkpoint" | "selectedWorkflow">,
): boolean {
  if (config.checkpoint !== draft.checkpoint) return false;
  const picked = config.templates?.picked;
  return picked === undefined || picked === (draft.selectedWorkflow || "");
}

export function reconcileDraftOnModelChange(
  prev: WorkspaceDraft,
  nextConfig: ModelConfigPayload,
): { draft: WorkspaceDraft; notices: string[] } {
  const notices: string[] = [];
  // Model options go along to a model of the same family; what it lacks is dropped below.
  const family = baseFamily(nextConfig.family);
  if (prev.optionsFamily && family !== prev.optionsFamily) prev = { ...prev, templateValues: {} };
  const next: WorkspaceDraft = {
    ...prev,
    checkpoint: nextConfig.checkpoint,
    optionsFamily: family,
  };

  // 1. Reconcile workflow template selection
  const workflowValues = new Set((nextConfig.templates?.workflows || []).map((w) => w.value));
  if (next.selectedWorkflow && !workflowValues.has(next.selectedWorkflow)) {
    next.selectedWorkflow = "";
    notices.push("Workflow selection reset for the selected model.");
  }

  // 2. Reconcile performance preset
  const perfChoices = nextConfig.performance_choices || [];
  if (perfChoices.length > 0 && !perfChoices.includes(next.performancePreset)) {
    next.performancePreset = nextConfig.selected_performance || perfChoices[0];
  } else if (perfChoices.length === 0) {
    next.performancePreset = "Model Defaults";
  }

  // 3. Reconcile template option values against current options schema. Values
  // of the model's other workflows (another workflow picked meanwhile) are kept
  // for switching back during the session; they are never sent.
  const validOptions = nextConfig.templates?.options || [];
  const listed = new Set(validOptions.flatMap((opt) => opt.targets.map((t) => t.template)));
  const filteredTemplateValues: Record<string, Record<string, unknown>> = {};
  if (nextConfig.checkpoint === prev.checkpoint) {
    const workflows = new Set((nextConfig.templates?.workflows || []).map((w) => w.value));
    for (const [group, values] of Object.entries(prev.templateValues)) {
      if (!listed.has(group) && workflows.has(group)) filteredTemplateValues[group] = values;
    }
  }
  let templateReset = false;
  for (const opt of validOptions) {
    // Only values the user set are carried over; a default stays unset so the
    // engine keeps applying its own.
    const existing = opt.targets
      .map((target) => prev.templateValues[target.template]?.[target.key])
      .find((value) => value !== undefined);
    if (existing === undefined) continue;
    let normalized = existing;
    if (
      opt.kind === "COMBO" &&
      opt.choices.length > 0 &&
      !opt.choices.map(String).includes(String(existing))
    ) {
      templateReset = true;
      continue;
    }
    if ((opt.kind === "INT" || opt.kind === "FLOAT") && typeof existing === "number") {
      const clamped = clampNumericOption(existing, opt.min, opt.max);
      if (clamped !== existing) {
        normalized = clamped;
        templateReset = true;
      }
    }
    // A value of another type (the previous model's "speed" was a choice, this
    // one's is a number) or one still out of range is dropped, not sent.
    if (!fitsKind(opt, normalized) || optionProblem(opt, normalized)) {
      templateReset = true;
      continue;
    }
    for (const target of opt.targets) {
      filteredTemplateValues[target.template] = {
        ...(filteredTemplateValues[target.template] || {}),
        [target.key]: normalized,
      };
    }
  }
  const listedBefore = Object.keys(prev.templateValues).filter((group) => listed.has(group));
  if (
    listedBefore.length > 0 &&
    listedBefore.every((group) => !filteredTemplateValues[group]) &&
    validOptions.length > 0
  ) {
    templateReset = true;
  }
  next.templateValues = filteredTemplateValues;
  if (templateReset) {
    notices.push("Adjusted model-specific template options.");
  }

  // 4. Reconcile resolution & size
  const resolutions = nextConfig.resolutions || [];
  if (resolutions.length > 0) {
    // A reused or typed size that is one of the model's presets selects that preset.
    if (next.aspectRatio === "Custom..." && !next.followSize) {
      const size = `${next.width}x${next.height}`;
      const preset = resolutions.find((r) => r === size || r.startsWith(`${size} `));
      if (preset) next.aspectRatio = preset;
    }
    const hasExactRatio = resolutions.includes(next.aspectRatio);
    if (next.followSize && nextConfig.recommendedResolution) {
      next.aspectRatio = nextConfig.recommendedResolution;
      if (nextConfig.recommendedSize) {
        next.width = nextConfig.recommendedSize[0];
        next.height = nextConfig.recommendedSize[1];
      }
    } else if (
      next.aspectRatio !== "Custom..." &&
      !hasExactRatio &&
      nextConfig.recommendedResolution
    ) {
      next.aspectRatio = nextConfig.recommendedResolution;
      if (nextConfig.recommendedSize) {
        next.width = nextConfig.recommendedSize[0];
        next.height = nextConfig.recommendedSize[1];
      }
      notices.push("Updated resolution to match the selected model.");
    }
  }

  // 5. Reconcile video / audio ranges
  const media = nextConfig.media;
  if (media?.length) {
    if (next.videoLength <= 0 || prev.checkpoint !== nextConfig.checkpoint) {
      next.videoLength = media.length.default;
    } else {
      next.videoLength = clampNumericOption(
        next.videoLength,
        media.length.min ?? null,
        media.length.max ?? null,
      );
    }
  } else {
    next.videoLength = 0;
  }

  if (media?.frame_rate) {
    if (next.videoFrameRate <= 0 || prev.checkpoint !== nextConfig.checkpoint) {
      next.videoFrameRate = media.frame_rate.default;
    } else {
      next.videoFrameRate = clampNumericOption(
        next.videoFrameRate,
        media.frame_rate.min ?? null,
        media.frame_rate.max ?? null,
      );
    }
  } else {
    next.videoFrameRate = 0;
  }

  if (media?.duration) {
    if (next.audioDuration <= 0 || prev.checkpoint !== nextConfig.checkpoint) {
      next.audioDuration = media.duration.default;
    } else {
      next.audioDuration = clampNumericOption(
        next.audioDuration,
        media.duration.min ?? null,
        media.duration.max ?? null,
      );
    }
  } else {
    next.audioDuration = 0;
  }

  // 6. Reconcile SDXL / GLIGEN / Hypernetwork / Hires / Reference Adapter
  if (!nextConfig.is_sdxl && next.refinerModel) {
    next.refinerModel = "";
    notices.push("Cleared SDXL refiner (unsupported by this model).");
  }
  if (
    !nextConfig.family_flags?.supports_gligen_hypernetwork &&
    (next.gligenModel || next.hypernetworkModel)
  ) {
    next.gligenModel = "";
    next.hypernetworkModel = "";
    notices.push("Cleared GLIGEN/Hypernetwork settings (unsupported by this model).");
  }
  if (
    (nextConfig.hires_upscalers?.length ?? 0) > 0 &&
    !nextConfig.hires_upscalers?.includes(next.hiresUpscaler)
  ) {
    next.hiresUpscaler = nextConfig.hires_upscalers![0];
  }
  const refModes = nextConfig.reference_adapter?.modes || ["none"];
  if (next.refAdapterMode !== "none" && !refModes.includes(next.refAdapterMode)) {
    next.refAdapterMode = "none";
    notices.push("Reset reference adapter (unsupported by this model).");
  }
  if (media && next.hiresEnabled) {
    next.hiresEnabled = false;
  }

  // Clear component overrides when checkpoint changes
  if (
    prev.checkpoint !== nextConfig.checkpoint &&
    Object.keys(next.imageComponentOverrides).length
  ) {
    next.imageComponentOverrides = {};
  }

  return { draft: next, notices };
}

export function validateGeneration(
  draft: WorkspaceDraft,
  caps: DerivedCapabilities,
  config: ModelConfigPayload | null,
  offline = false,
): ValidationIssue[] {
  const issues: ValidationIssue[] = [];
  if (!draft.checkpoint) {
    issues.push({ field: "checkpoint", message: "Select a model first." });
    return issues;
  }
  if (!config || config.checkpoint !== draft.checkpoint) {
    issues.push({ field: "config", message: "Loading model capabilities..." });
    return issues;
  }
  if (offline && config.first_use?.files.length) {
    issues.push({
      field: "checkpoint",
      message: "RuinedFooocus is offline. Go online to download a model.",
    });
  }
  const missingInputs = workflowInputsIssue(draft, config);
  if (missingInputs) issues.push(missingInputs);
  // On Automatic the model's edit workflow reads them; a model without one can't.
  if (
    caps.workspace === "images" &&
    !draft.selectedWorkflow &&
    draft.referenceImages.length > 0 &&
    !readsReferences(config)
  ) {
    issues.push({ field: "workflowInputs", message: NO_REFERENCES });
  }
  const guide = caps.isImage ? activeGuide(draft, config) : null;
  if (guide?.needsModel && !listedControlModel(draft.cnModel, config)) {
    issues.push({
      field: "workflowInputs",
      message: "Choose a ControlNet model, or use the picture itself.",
    });
  }
  if (guide?.kind === "alimama" && !draft.controlOpts.inpaint_image) {
    issues.push({ field: "workflowInputs", message: "Add the picture AliMama should change." });
  }
  if (caps.requiresMediaImage && !draft.startImage) {
    issues.push({ field: "startImage", message: "Add an input image for this model." });
  }
  if (caps.requiresEndImage && draft.startImage && !draft.endImage) {
    issues.push({
      field: "endImage",
      message: "This model makes a video between two images: add an end image too.",
    });
  }
  if (caps.supportsLayered && !draft.layerSource) {
    issues.push({ field: "layerSource", message: "Add an image to split into layers." });
  }
  if (caps.requiresMediaVideo && !draft.inputVideo) {
    issues.push({ field: "inputVideo", message: "Add an input video for this model." });
  }
  if (caps.requiresMediaAudio && !draft.inputAudio) {
    issues.push({ field: "inputAudio", message: "Add input audio for this model." });
  }
  // A model whose workflows take different inputs: what was given must match one.
  const ways = config.media?.ways;
  // A file kept from another model that this one does not take is not sent.
  const given = [
    ...(caps.supportsMediaImage && draft.startImage ? ["image"] : []),
    ...(caps.supportsMediaVideo && draft.inputVideo ? ["video"] : []),
    ...(caps.supportsMediaAudio && draft.inputAudio ? ["audio"] : []),
  ];
  if (caps.mediaKind && !matchesWay(ways, given) && !draft.selectedWorkflow) {
    issues.push({
      field: "media",
      message: "These inputs match no workflow of this model; use one of the combinations listed.",
    });
  }
  if (caps.isAudioCpp && caps.supportsPrompt && !draft.prompt.trim()) {
    issues.push({ field: "prompt", message: "Write the text first." });
  }
  const all = config.templates?.options || [];
  const read = activeReader(all, draft.templateValues);
  const options = shownOptions(all, read);
  const missing = options.some(
    (opt) =>
      opt.required &&
      !isFilled(
        opt.targets
          .map((target) => draft.templateValues[target.template]?.[target.key])
          .find((value) => value !== undefined) ?? shownDefault(opt),
      ),
  );
  if (missing) {
    issues.push({
      field: "templateOptions",
      message: "Fill in the options marked *; this model needs them.",
    });
  }
  const invalid = options.some((opt) =>
    optionProblem(
      opt,
      opt.targets
        .map((target) => draft.templateValues[target.template]?.[target.key])
        .find((value) => value !== undefined),
    ),
  );
  if (invalid) issues.push({ field: "templateOptions", message: OPTION_VALUES_MESSAGE });
  if (caps.supportsSize && (draft.width < 64 || draft.height < 64)) {
    issues.push({ field: "size", message: "Width and height must be at least 64 px." });
  }
  if (caps.supportsSize && (draft.width > 16384 || draft.height > 16384)) {
    issues.push({ field: "size", message: "Width and height can be at most 16384 px." });
  }
  if (draft.imageNumber > 64) {
    issues.push({ field: "imageNumber", message: "The number of images can be at most 64." });
  }
  if (caps.videoLengthRange && draft.videoLength > 0) {
    const { min, max } = caps.videoLengthRange;
    if (
      (min !== undefined && draft.videoLength < min) ||
      (max !== undefined && draft.videoLength > max)
    ) {
      issues.push({
        field: "videoLength",
        message: "Video frame count is outside allowed bounds.",
      });
    }
  }
  if (caps.videoFrameRateRange && draft.videoFrameRate > 0) {
    const { min, max } = caps.videoFrameRateRange;
    if (
      (min !== undefined && draft.videoFrameRate < min) ||
      (max !== undefined && draft.videoFrameRate > max)
    ) {
      issues.push({ field: "videoFrameRate", message: "Frame rate is outside allowed bounds." });
    }
  }
  if (caps.audioDurationRange && draft.audioDuration > 0) {
    const { min, max } = caps.audioDurationRange;
    if (
      (min !== undefined && draft.audioDuration < min) ||
      (max !== undefined && draft.audioDuration > max)
    ) {
      issues.push({ field: "audioDuration", message: "Audio duration is outside allowed bounds." });
    }
  }
  if (caps.supportsReferenceAdapter && draft.refAdapterMode !== "none" && !draft.refAdapterImg) {
    issues.push({
      field: "refAdapterImg",
      message: "Add a reference image or set Reference adapter to None.",
    });
  }
  if (caps.supportsGligenHypernetwork && draft.gligenModel) {
    const activeBoxes = draft.gligenBoxes.filter((b) => b.text.trim());
    if (activeBoxes.length === 0) {
      issues.push({ field: "gligenBoxes", message: "Add at least one labelled GLIGEN box." });
    }
  }
  return issues;
}

export function countSectionOverrides(
  draft: WorkspaceDraft,
  config: ModelConfigPayload | null,
): Record<string, number> {
  const samplingOverrides = (config?.sampling?.rows || []).filter((r) => r.canReset).length;
  // Only the current model's controls that apply now and were set count.
  const templateOptions = config?.templates?.options || [];
  const read = activeReader(templateOptions, draft.templateValues);
  const templateCount = templateOptions.filter(
    (opt) =>
      isOptionActive(opt, read) &&
      opt.targets.some(
        (target) => draft.templateValues[target.template]?.[target.key] !== undefined,
      ),
  ).length;
  const conditioningCount =
    (activeGuide(draft, config) ? 1 : 0) +
    (draft.img2imgPath ? 1 : 0) +
    (draft.referenceImages.length > 0 ? 1 : 0) +
    (draft.refAdapterMode !== "none" ? 1 : 0) +
    (draft.gligenModel ? 1 : 0);

  const guidanceCount =
    (draft.cfgGuidanceMode !== "Off" ? 1 : 0) +
    (config?.is_sdxl && draft.freeuV2 ? 1 : 0) +
    (draft.vaeTiled ? 1 : 0) +
    (draft.samplingShift.trim() ? 1 : 0) +
    (config?.is_sdxl && draft.pagScale.trim() ? 1 : 0) +
    Object.keys(draft.guidanceValues).length;

  const extrasCount =
    (draft.autoNegative ? 1 : 0) +
    (draft.outputFormat !== "png" || draft.outputBitDepth || draft.outputColorSpace ? 1 : 0);

  return {
    sampling: samplingOverrides,
    template: templateCount,
    hires: Number(draft.hiresEnabled) + Number(draft.faceDetail),
    upscale: draft.upscaler !== "Off" ? 1 : 0,
    conditioning: conditioningCount,
    guidance: guidanceCount,
    models:
      draft.selectedLoras.length +
      (draft.schedLora.mode !== "off" ? 1 : 0) +
      (draft.modelRecipePath.trim() ? 1 : 0) +
      (draft.refinerModel ? 1 : 0) +
      (draft.hypernetworkModel ? 1 : 0),
    extras: extrasCount,
  };
}

/** What an image-to-image strength keeps of the picture. Measured with a detailed anime
 * character: both eyes, hand and straps stayed at 0.35 to 0.5; at 0.65 clips, straps and sleeves
 * were drawn anew; at 0.8 the clothes followed the prompt and the pose was another one. */
export function keptAt(strength: number): string {
  if (strength <= 0.5) return "Keeps the pose, face and clothes; colors hardly change.";
  if (strength < 0.75)
    return "Keeps the pose, but redraws details such as hair clips, straps and sleeves.";
  return "Follows the prompt; pose, hands and clothes may change.";
}
