import type { ModelConfigPayload, TemplateOptionItem } from "../api/types.ts";
import { activeGuide, listedControlModel } from "./controlGuides.ts";
import { controlPayload } from "../components/create/controlOptionsState.ts";
import { guidancePayload } from "../components/create/guidanceValues.ts";
import { buildScheduledLoraPayload } from "../components/create/scheduledLoraState.ts";
import {
  getTemplateOptionValue,
  activeReader,
  isFilled,
  shownDefault,
  isOptionActive,
  shownOptions,
  OPTION_VALUES_MESSAGE,
  optionId,
  optionProblem,
  takesEndImage,
  type DerivedCapabilities,
  type WorkspaceDraft,
} from "./workspaceCapabilities.ts";

export interface MediaWorkflowSummary {
  template: string;
  title: string;
  description: string;
  tasks: string[];
  makes: "image" | "video" | "audio" | "3d" | "text" | "midi";
  images: number;
  videos: number;
  audios: number;
  models: number;
  source_extensions?: string[] | null;
  prompt: boolean;
  negative: boolean;
  voice_ref?: boolean;
  /** audio.cpp: the model can play while it generates. */
  streams?: boolean;
  /** audio.cpp: what the prompt box is for ("prompt" or "transcript"). */
  prompt_role?: string | null;
  /** What the prompt box takes for this model and task, where it has a set form. */
  prompt_hint?: string | null;
  /** audio.cpp: options the model needs before it can run. */
  required?: string[];
  installed: boolean;
  missing: string[];
  /** Bytes its missing files take, and the VRAM a run needs (estimated). */
  download_bytes?: number | null;
  vram_bytes?: number | null;
  options: TemplateOptionItem[];
}

function buildFilteredTemplateOptions(
  options: TemplateOptionItem[],
  templateValues: Record<string, Record<string, unknown>>,
): Record<string, Record<string, unknown>> {
  // Only values the user set for the current model's options are sent: unset
  // options keep the engine's defaults, and values left from another model
  // (stale overrides) are dropped because only current options are read.
  const result: Record<string, Record<string, unknown>> = {};
  const read = activeReader(options, templateValues);
  for (const opt of options) {
    if (!isOptionActive(opt, read)) continue; // e.g. a strength with no adapter
    const isSet = opt.targets.some(
      (target) => templateValues[target.template]?.[target.key] !== undefined,
    );
    const val = isSet ? getTemplateOptionValue(templateValues, opt) : shownDefault(opt);
    if (val === undefined) continue;
    for (const target of opt.targets) {
      result[target.template] = {
        ...(result[target.template] || {}),
        [target.key]: val,
      };
    }
  }
  return result;
}

/**
 * Builds the `POST /api/v1/generation/jobs` payload strictly from active
 * capabilities so unsupported or cross-engine fields never leak into requests.
 */
export function buildGenerationPayload(
  draft: WorkspaceDraft,
  caps: DerivedCapabilities,
  config: ModelConfigPayload | null,
): Record<string, unknown> {
  const options = [...caps.primaryTemplateOptions, ...caps.advancedTemplateOptions];
  const comfyTemplateOptions = buildFilteredTemplateOptions(options, draft.templateValues);

  // 1. Audio.cpp path: only prompt (if needed), seed, and declared audiocpp options
  if (caps.isAudioCpp) {
    return {
      checkpoint: draft.checkpoint,
      prompt: caps.supportsPrompt ? draft.prompt : "",
      negative_prompt: "",
      seed: draft.randomSeed ? -1 : draft.seed,
      random_seed: draft.randomSeed,
      image_number: 1,
      comfy_template_options: comfyTemplateOptions,
      stream_audio: Boolean(config?.audiocpp?.streams && draft.streamAudio),
    };
  }

  const samplingVals: Record<string, unknown> = {};
  for (const row of config?.sampling?.rows || []) {
    samplingVals[row.key] = row.value;
  }

  // 2. ComfyUI Video / 3D / Audio path: spatial size + media controls + sampling + template opts
  if (caps.mediaKind) {
    const payload: Record<string, unknown> = {
      checkpoint: draft.checkpoint,
      prompt: caps.supportsPrompt ? draft.prompt : "",
      negative_prompt: caps.supportsNegative ? draft.negativePrompt : "",
      seed: caps.supportsSeed ? (draft.randomSeed ? -1 : draft.seed) : -1,
      random_seed: caps.supportsSeed ? draft.randomSeed : true,
      image_number: 1,
      comfy_template: draft.selectedWorkflow,
      comfy_template_options: comfyTemplateOptions,
    };

    if (caps.supportsSampling) {
      if (draft.performancePreset) payload.performance = draft.performancePreset;
      if (typeof samplingVals.custom_steps === "number") payload.steps = samplingVals.custom_steps;
      if (typeof samplingVals.cfg === "number") payload.cfg = samplingVals.cfg;
      if (typeof samplingVals.sampler_name === "string")
        payload.sampler_name = samplingVals.sampler_name;
      if (typeof samplingVals.scheduler === "string") payload.scheduler = samplingVals.scheduler;
      if (typeof samplingVals.clip_skip === "number") payload.clip_skip = samplingVals.clip_skip;
    }
    if (config?.speed?.lora && draft.turbo) {
      const { lora, strength, steps, cfg } = config.speed;
      payload.loras = [{ name: lora, strength }];
      payload.steps = steps;
      payload.cfg = cfg;
      // A named performance brings its own steps: "Model Defaults" ran 20 with Turbo ticked.
      delete payload.performance;
    }
    if (caps.supportsSize) {
      payload.width = draft.width;
      payload.height = draft.height;
      payload.aspect_ratio = draft.aspectRatio;
    }
    if (caps.videoLengthRange && draft.videoLength > 0) {
      payload.video_length = draft.videoLength;
    }
    if (caps.videoFrameRateRange && draft.videoFrameRate > 0) {
      payload.video_frame_rate = draft.videoFrameRate;
    }
    if (caps.audioDurationRange && draft.audioDuration > 0) {
      payload.audio_duration = draft.audioDuration;
    }
    if (caps.supportsMediaImage && draft.startImage) {
      payload.media_image = draft.startImage.path;
    }
    if (takesEndImage(caps, draft) && draft.endImage) {
      payload.media_end_image = draft.endImage.path;
    }
    if (caps.supportsMediaVideo && draft.inputVideo) {
      payload.media_video = draft.inputVideo.path;
    }
    if (caps.supportsMediaAudio && draft.inputAudio) {
      payload.media_audio = draft.inputAudio.path;
    }
    if (Object.keys(draft.imageComponentOverrides).length > 0) {
      payload.image_component_overrides = draft.imageComponentOverrides;
    }
    return payload;
  }

  // 3. ComfyUI Images path: full image features gated by model capabilities
  // Only what this model can do: a guide or a ControlNet kept from another one stays behind.
  const guide = activeGuide(draft, config);
  const alimama = guide?.kind === "alimama";
  const controlModel = guide && !guide.own ? listedControlModel(draft.cnModel, config) : "";
  const unet = Boolean(config?.is_sdxl);

  const guidanceFieldList = config?.guidance_fields || [];
  const guidance: Record<string, unknown> = {
    cfg_guidance_mode: caps.supportsUsesCfg ? draft.cfgGuidanceMode : "Off",
    freeu_v2: unet && draft.freeuV2,
    // It works on a painted mask, and here only AliMama has one.
    differential_diffusion:
      alimama && draft.controlOpts.inpaint_mode === "mask" && draft.diffDiffusion,
    vae_tiled: caps.supportsTiledVae && draft.vaeTiled,
    image_resize_mode: draft.img2imgPath && !guide ? draft.imageResizeMode : "preserve",
  };
  if (caps.supportsSamplingShift && draft.samplingShift.trim()) {
    guidance.sampling_shift = Number(draft.samplingShift);
  }
  if (unet && caps.supportsUsesCfg && draft.pagScale.trim()) {
    guidance.pag_scale = Number(draft.pagScale);
  }
  Object.assign(
    guidance,
    guidancePayload(guidanceFieldList, draft.guidanceValues, [
      "model",
      ...(caps.isLcmSampler ? (["lcm"] as const) : []),
      ...(caps.supportsTiledVae && draft.vaeTiled ? (["vae"] as const) : []),
      ...(draft.hiresEnabled && caps.supportsHires ? (["hires"] as const) : []),
    ]),
  );

  const scheduledLora = caps.supportsScheduledLora
    ? buildScheduledLoraPayload(draft.schedLora, config?.lora_hooks?.clip !== false)
    : undefined;

  const refAdapterPayload =
    caps.supportsReferenceAdapter && draft.refAdapterMode !== "none"
      ? {
          reference_adapter: draft.refAdapterMode,
          reference_adapter_model: draft.refAdapterModel,
          ...(draft.refAdapterMode !== "photomaker"
            ? { reference_adapter_vision: draft.refAdapterVision }
            : {}),
          reference_adapter_strength:
            draft.refAdapterMode === "photomaker" ? 1 : draft.refAdapterStrength,
          reference_adapter_image: draft.refAdapterImg?.path || "",
        }
      : undefined;

  const payload: Record<string, unknown> = {
    prompt: draft.prompt,
    negative_prompt: caps.supportsNegative ? draft.negativePrompt : "",
    checkpoint: draft.checkpoint,
    performance: draft.performancePreset,
    width: draft.width,
    height: draft.height,
    aspect_ratio: draft.aspectRatio,
    steps: typeof samplingVals.custom_steps === "number" ? samplingVals.custom_steps : undefined,
    cfg: typeof samplingVals.cfg === "number" ? samplingVals.cfg : undefined,
    sampler_name:
      typeof samplingVals.sampler_name === "string" ? samplingVals.sampler_name : undefined,
    scheduler: typeof samplingVals.scheduler === "string" ? samplingVals.scheduler : undefined,
    clip_skip: typeof samplingVals.clip_skip === "number" ? samplingVals.clip_skip : undefined,
    seed: draft.randomSeed ? -1 : draft.seed,
    random_seed: draft.randomSeed,
    image_number: draft.imageNumber,
    styles: draft.selectedStyles,
    loras: draft.selectedLoras,
    auto_negative: caps.supportsNegative && draft.autoNegative,
    random_prompt: draft.randomPrompt || undefined,
    comfy_template: draft.selectedWorkflow,
    comfy_template_options: comfyTemplateOptions,
    automatic_upscale: draft.upscaler,
    automatic_upscale_target:
      draft.upscaler !== "Off" && draft.img2imgPath ? draft.upscaleTarget : "Generated image",
    automatic_upscale_factor:
      draft.upscaleFactor !== "any" && draft.upscaler !== "Off"
        ? Number(draft.upscaleFactor)
        : undefined,
    hires_enabled: caps.supportsHires && draft.hiresEnabled,
    face_detail: caps.supportsHires && draft.faceDetail,
    seamless: (caps.supportsSeamless && !draft.hiresEnabled && draft.seamless) || undefined,
    guidance,
    reference_images: draft.referenceImages.map((r) => r.path),
    // AliMama changes a picture of its own.
    img2img_image: (!alimama && draft.img2imgPath) || undefined,
    img2img_strength: !guide && draft.img2imgPath ? draft.img2imgStrength : undefined,
    cn_selection: guide ? draft.cnSelection : undefined,
    cn_model: controlModel || undefined,
    cn_strength: guide ? draft.cnStrength : undefined,
    cn_start: guide ? draft.cnStart : undefined,
    cn_stop: guide ? draft.cnStop : undefined,
    control_recipe: alimama ? "alimama-inpaint" : guide?.union ? "union" : undefined,
    controlnet: guide
      ? controlPayload(
          draft.controlOpts,
          guide.kind,
          alimama ? "alimama-inpaint" : guide.union ? "union" : "ordinary",
        )
      : undefined,
  };

  if (draft.savedSettings?.path) {
    payload.preset_selection = draft.savedSettings.path;
    payload.preset_mode = draft.savedSettings.mode ?? 7;
  }
  if (scheduledLora) {
    payload.scheduled_lora = scheduledLora;
  }
  if (refAdapterPayload) {
    payload.reference_adapter = refAdapterPayload;
  }
  if (caps.supportsHires && draft.hiresEnabled) {
    payload.hires_scale = draft.hiresScale;
    payload.hires_upscaler = draft.hiresUpscaler;
    payload.hires_steps = draft.hiresSteps;
    payload.hires_denoise = draft.hiresDenoise;
  }
  if (caps.supportsOutputFormat) {
    payload.output_format = draft.outputFormat;
    if (draft.outputBitDepth) payload.output_bit_depth = draft.outputBitDepth;
    if (draft.outputColorSpace) payload.output_color_space = draft.outputColorSpace;
    if (draft.outputFormat === "avif") payload.output_crf = draft.outputCrf;
  }
  if (caps.supportsYamlRecipe && draft.modelRecipePath.trim()) {
    payload.model_recipe_path = draft.modelRecipePath.trim();
    payload.extra = { clip_layer_source: draft.clipLayerSource };
  }
  if (Object.keys(draft.imageComponentOverrides).length > 0) {
    payload.image_component_overrides = draft.imageComponentOverrides;
  }
  if (caps.supportsLayered) {
    payload.qwen_layer_count = draft.qwenLayerCount;
    if (draft.layerSource) payload.qwen_layer_source = draft.layerSource.path;
  }
  if (caps.supportsRefiner && draft.refinerModel) {
    payload.sdxl_refiner = {
      sdxl_refiner_model: draft.refinerModel,
      sdxl_refiner_switch_step: draft.refinerSwitch,
    };
  }
  if (caps.supportsGligenHypernetwork && draft.hypernetworkModel) {
    payload.hypernetwork = {
      hypernetwork_model: draft.hypernetworkModel,
      hypernetwork_strength: draft.hypernetworkStrength,
    };
  }
  if (caps.supportsGligenHypernetwork && draft.gligenModel) {
    payload.gligen = {
      gligen_model: draft.gligenModel,
      gligen_layout: JSON.stringify(draft.gligenBoxes.filter((b) => b.text.trim())),
    };
  }
  return payload;
}

export interface MediaWorkflowInputs {
  sourceKind: "video" | "audio" | "3d";
  sourcePath: string;
  prompt: string;
  negative: string;
  imagePath?: string;
  voiceRefPath?: string;
  values: Record<string, unknown>;
  /** Play while it generates, where the row streams. */
  streamAudio?: boolean;
}

export function acceptsMediaSource(row: MediaWorkflowSummary, path: string): boolean {
  if (!path || !row.source_extensions?.length) return true;
  const lower = path.toLowerCase();
  return row.source_extensions.some((suffix) => lower.endsWith(suffix));
}

const OPEN_FIRST: Record<string, string> = {
  video: "Open a video first.",
  audio: "Open a recording first.",
  "3d": "Open a 3D model first.",
};

export function validateMediaWorkflow(
  row: MediaWorkflowSummary | null,
  inputs: MediaWorkflowInputs,
): string | null {
  if (!row) return "Select a workflow first.";
  if (!acceptsMediaSource(row, inputs.sourcePath)) return "Select a workflow first.";
  if (!inputs.sourcePath) return OPEN_FIRST[inputs.sourceKind] ?? "Select a workflow first.";
  if (row.images > 0 && !inputs.imagePath) return "Upload or select the required input image.";
  if (row.voice_ref && !inputs.voiceRefPath) return "Select a reference voice recording.";
  if (row.prompt_role === "transcript" && !inputs.prompt.trim())
    return "Enter the transcript to align.";
  const group = row.template.startsWith("audiocpp:") ? "audiocpp" : row.template;
  const read = editorReader(row, inputs.values, group);
  const shown = shownOptions(row.options, read);
  for (const opt of shown) {
    if (opt.required && !isFilled(inputs.values[optionId(opt, group)] ?? shownDefault(opt)))
      return "Fill in the options marked *; this model needs them.";
  }
  if (shown.some((opt) => optionProblem(opt, inputs.values[optionId(opt, group)])))
    return OPTION_VALUES_MESSAGE;
  return null;
}

/** Reads an Editor row's effective value by target (values are keyed by control
 * identity; an unset control reads as its default). */
export function editorReader(
  row: MediaWorkflowSummary,
  values: Record<string, unknown>,
  group: string,
) {
  return (template: string, key: string) => {
    const opt = row.options.find(
      (o) => o.targets?.[0]?.template === template && o.targets?.[0]?.key === key,
    );
    if (!opt) return undefined;
    // An untouched control is its default (a switch left on stays on).
    const value = values[optionId(opt, group)];
    return value !== undefined ? value : opt.default;
  };
}

export function buildMediaWorkflowPayload(
  row: MediaWorkflowSummary,
  inputs: MediaWorkflowInputs,
): Record<string, unknown> {
  const isAudioCpp = row.template.startsWith("audiocpp:");
  // A mesh tool (decimate, unwrap, render) runs ComfyUI's mesh nodes on the GPU,
  // named like an engine model rather than a workflow.
  const isMeshTool = row.template.startsWith("mesh:");
  // Only settings the user changed are sent, so each engine keeps its own defaults
  // and an explicit false or 0 is kept. Values go where the option's targets say;
  // a row without targets uses the group its engine reads (audio.cpp's "audiocpp",
  // a ComfyUI workflow's template id), so no value is dropped.
  const group = isAudioCpp ? "audiocpp" : row.template;
  const options: Record<string, Record<string, unknown>> = {};
  // Values are keyed by each control's own identity (scope + target), so a
  // one-run override and the model default of the same name stay separate.
  const read = editorReader(row, inputs.values, group);
  for (const opt of row.options) {
    if (!isOptionActive(opt, read)) continue; // e.g. a strength with no adapter
    const val = inputs.values[optionId(opt, group)] ?? shownDefault(opt);
    if (val === undefined) continue;
    const targets = opt.targets?.length ? opt.targets : [{ template: group, key: opt.name }];
    for (const target of targets) {
      options[target.template] = {
        ...(options[target.template] || {}),
        [target.key]: val,
      };
    }
  }
  const sourceField =
    inputs.sourceKind === "video"
      ? "media_video"
      : inputs.sourceKind === "audio"
        ? "media_audio"
        : "media_model";

  const payload: Record<string, unknown> = {
    checkpoint: isAudioCpp || isMeshTool ? row.template : "",
    prompt: row.prompt ? inputs.prompt : "",
    negative_prompt: row.negative ? inputs.negative : "",
    comfy_template: isAudioCpp || isMeshTool ? "" : row.template,
    comfy_as_is: !isAudioCpp && !isMeshTool,
    [sourceField]: inputs.sourcePath,
    comfy_template_options: options,
  };
  if (isAudioCpp && row.streams && inputs.streamAudio) payload.stream_audio = true;
  if (row.voice_ref && inputs.voiceRefPath) {
    payload.media_voice = inputs.voiceRefPath;
  }
  if (row.images > 0 && inputs.imagePath) {
    payload.media_image = inputs.imagePath;
  }
  return payload;
}
