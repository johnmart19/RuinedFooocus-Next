import type { LoraPlace } from "./loraPresets.ts";
import { scheduledLoraFromReplay } from "../components/create/scheduledLoraState.ts";
import {
  createDefaultDraft,
  replayTemplatePatch,
  type WorkspaceDraft,
} from "./workspaceCapabilities.ts";

/** Draft fields a reuse keeps: how the user likes to work, not what one job used. */
const KEPT_ON_REUSE = [
  "performancePreset",
  "imageNumber",
  "autoNegative",
  "outputFormat",
  "outputBitDepth",
  "outputColorSpace",
  "outputCrf",
  "streamAudio",
] as const satisfies readonly (keyof WorkspaceDraft)[];

/**
 * The draft a reuse sets. A saved result (``from_result``) is a complete job: it
 * starts from a clean job (no earlier LoRAs, source or reference images,
 * controls, masks, scheduled LoRA, hires or media inputs) with only the user's
 * preferences kept, then takes what the result saved. A partial handoff
 * (Models → Use in Create, Chat → Send prompt, Editor → Create) only sets what
 * it names.
 */
export function replayPatch(
  replay: Record<string, unknown>,
  ckpt: string,
  current: WorkspaceDraft,
): Partial<WorkspaceDraft> {
  let patch: Partial<WorkspaceDraft> = {};
  if (replay.from_result === true) {
    const fresh = createDefaultDraft();
    for (const key of KEPT_ON_REUSE) {
      (fresh as unknown as Record<string, unknown>)[key] = current[key];
    }
    patch = { ...fresh, checkpoint: current.checkpoint };
  }
  if (ckpt) patch.checkpoint = ckpt;
  if (typeof replay.prompt === "string") patch.prompt = replay.prompt;
  if (typeof replay.negative === "string") patch.negativePrompt = replay.negative;
  // The workflow and model-specific values (a workflow's options, audio.cpp's
  // request, model and adapter settings), grouped by where each goes. A saved
  // result replaces the draft's; the model's options, once loaded, drop any
  // that no longer apply.
  Object.assign(patch, replayTemplatePatch(replay));
  // They belong to the replayed model, whatever family was chosen before.
  if (patch.templateValues) patch.optionsFamily = "";
  if (typeof replay.width === "number") {
    patch.width = replay.width;
    patch.aspectRatio = "Custom...";
    patch.followSize = false;
  }
  if (typeof replay.height === "number") {
    patch.height = replay.height;
    patch.aspectRatio = "Custom...";
    patch.followSize = false;
  }
  if (typeof replay.seed === "number") {
    patch.seed = replay.seed;
    patch.randomSeed = false;
  }
  if (typeof replay.automatic_upscale === "string") {
    patch.upscaler = replay.automatic_upscale || "Off";
  }
  if (typeof replay.automatic_upscale_target === "string") {
    patch.upscaleTarget = replay.automatic_upscale_target || "Generated image";
  }
  if (Array.isArray(replay.style_selection)) {
    patch.selectedStyles = replay.style_selection.map(String);
  }
  if (typeof replay.video_length === "number") patch.videoLength = replay.video_length;
  if (typeof replay.video_frame_rate === "number") patch.videoFrameRate = replay.video_frame_rate;
  if (typeof replay.audio_duration === "number") patch.audioDuration = replay.audio_duration;
  if (typeof replay.media_image === "string" && typeof replay.media_image_url === "string") {
    patch.startImage = { path: replay.media_image, url: replay.media_image_url };
  } else if (typeof replay.base_model_name === "string") {
    patch.startImage = null;
  }
  if (
    patch.startImage &&
    typeof replay.media_end_image === "string" &&
    typeof replay.media_end_image_url === "string"
  ) {
    patch.endImage = { path: replay.media_end_image, url: replay.media_end_image_url };
  } else if (typeof replay.base_model_name === "string") {
    patch.endImage = null;
  }
  if (typeof replay.media_video === "string" && typeof replay.media_video_url === "string") {
    patch.inputVideo = { path: replay.media_video, url: replay.media_video_url };
  } else if (typeof replay.base_model_name === "string") {
    patch.inputVideo = null;
  }
  if (typeof replay.media_audio === "string" && typeof replay.media_audio_url === "string") {
    patch.inputAudio = { path: replay.media_audio, url: replay.media_audio_url };
  } else if (typeof replay.base_model_name === "string") {
    patch.inputAudio = null;
  }
  const replayedSchedLora = scheduledLoraFromReplay(replay);
  if (replayedSchedLora) {
    patch.schedLora = replayedSchedLora;
  }
  if (typeof replay.hires_enabled === "boolean") patch.hiresEnabled = replay.hires_enabled;
  if (typeof replay.face_detail === "boolean") patch.faceDetail = replay.face_detail;
  if (typeof replay.base_model_name === "string" || replay.seamless)
    patch.seamless = ["both", "x", "y"].includes(String(replay.seamless))
      ? (replay.seamless as WorkspaceDraft["seamless"])
      : "";
  if (typeof replay.hires_scale === "number") patch.hiresScale = replay.hires_scale;
  if (typeof replay.hires_upscaler === "string") patch.hiresUpscaler = replay.hires_upscaler;
  if (typeof replay.hires_steps === "number") patch.hiresSteps = replay.hires_steps;
  if (typeof replay.hires_denoise === "number") patch.hiresDenoise = replay.hires_denoise;
  if (typeof replay.img2img_path === "string" && replay.img2img_path) {
    patch.img2imgPath = replay.img2img_path;
    patch.img2imgUrl = typeof replay.img2img_url === "string" ? replay.img2img_url : null;
    // The picture itself, at the picture's own strength: ControlNet's starts at 1, which drew
    // over all of it.
    patch.cnSelection = "None";
  }
  const parts = replay.image_component_overrides;
  if (parts && typeof parts === "object" && !Array.isArray(parts)) {
    // Its text encoder and VAE, also where it had the automatic ones and the model has a
    // choice saved since.
    patch.imageComponentOverrides = Object.fromEntries(
      Object.entries(parts).map(([slot, file]) => [slot, typeof file === "string" ? file : null]),
    );
  }
  if (Array.isArray(replay.loras)) {
    const parsed: WorkspaceDraft["selectedLoras"] = [];
    const places = (replay.lora_places || {}) as Record<
      string,
      { place?: LoraPlace; prompt?: string; words?: string }
    >;
    for (const item of replay.loras) {
      if (Array.isArray(item) && item.length >= 2 && typeof item[1] === "string") {
        const [wStr, ...rest] = item[1].split(" - ");
        const name = rest.join(" - ");
        const strength = Number(wStr);
        if (name && name !== "None" && Number.isFinite(strength)) {
          const own = places[name];
          // Styles are not applied again, so the words RF added become the character's text.
          const prompt = [own?.words, own?.prompt].filter(Boolean).join(", ");
          parsed.push({ name, strength, ...(own?.place ? { place: own.place, prompt } : {}) });
        }
      }
    }
    if (parsed.length > 0) patch.selectedLoras = parsed;
    // A video made without its model's speed LoRA is repeated without it.
    if (typeof replay.video_length === "number")
      patch.turbo = parsed.some((lora) => /turbo/i.test(lora.name));
  }
  return patch;
}
