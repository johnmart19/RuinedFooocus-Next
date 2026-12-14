/** State, payload serialization, and replay helpers for native Scheduled LoRA hooks. */

export type ScheduledLoraMode = "off" | "keyframes" | "interpolated" | "floats";
export type ScheduledLoraSourceType = "lora" | "checkpoint";
export type ScheduledLoraInterpolation = "linear" | "ease_in" | "ease_out" | "ease_in_out";

export interface ScheduledLoraKeyframe {
  start: number;
  strength: number;
}

export interface ScheduledLoraExtraSource {
  type: ScheduledLoraSourceType;
  name: string;
  model_strength: number;
  clip_strength: number;
}

export interface ScheduledLoraState {
  mode: ScheduledLoraMode;
  sourceType: ScheduledLoraSourceType;
  model: string;
  modelStrength: number;
  clipStrength: number;
  scheduleClip: boolean;
  keyframes: ScheduledLoraKeyframe[];
  interpolation: ScheduledLoraInterpolation;
  start: number;
  end: number;
  strengthStart: number;
  strengthEnd: number;
  keyframeCount: number;
  strengthsText: string;
  extraSources: ScheduledLoraExtraSource[];
}

export const DEFAULT_SCHEDULED_LORA: ScheduledLoraState = {
  mode: "off",
  sourceType: "lora",
  model: "",
  modelStrength: 1.0,
  clipStrength: 0.0,
  scheduleClip: false,
  keyframes: [
    { start: 0, strength: 1.0 },
    { start: 0.5, strength: 0.0 },
  ],
  interpolation: "linear",
  start: 0.0,
  end: 1.0,
  strengthStart: 1.0,
  strengthEnd: 0.0,
  keyframeCount: 5,
  strengthsText: "1, 0",
  extraSources: [],
};

const clamp = (value: number, low: number, high: number): number => {
  if (!Number.isFinite(value)) return low;
  return Math.min(high, Math.max(low, value));
};

export function normalizeKeyframes(keyframes: ScheduledLoraKeyframe[]): ScheduledLoraKeyframe[] {
  const cleaned = keyframes
    .filter((row) => row && Number.isFinite(row.start) && Number.isFinite(row.strength))
    .slice(0, 100)
    .map((row, index) => ({
      start: index === 0 ? 0 : clamp(Number(row.start), 0.001, 1),
      strength: clamp(Number(row.strength), -20, 20),
    }));
  if (!cleaned.length) {
    return [
      { start: 0, strength: 1 },
      { start: 0.5, strength: 0 },
    ];
  }
  const rest = cleaned.slice(1).sort((a, b) => a.start - b.start);
  const result: ScheduledLoraKeyframe[] = [{ start: 0, strength: cleaned[0].strength }];
  for (const row of rest) {
    const prevStart = result[result.length - 1].start;
    const nextStart = row.start > prevStart ? row.start : Number((prevStart + 0.01).toFixed(4));
    if (nextStart <= 1) {
      result.push({ start: nextStart, strength: row.strength });
    }
  }
  return result;
}

export function parseStrengthsList(text: string): number[] {
  const trimmed = text.trim();
  if (!trimmed) return [1, 0];
  if (trimmed.startsWith("[")) {
    try {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed)) {
        const nums = parsed
          .map((v) => Number(v))
          .filter((v) => Number.isFinite(v))
          .slice(0, 100)
          .map((v) => clamp(v, -20, 20));
        if (nums.length > 0) return nums;
      }
    } catch {
      // Fall back to token splitting below.
    }
  }
  const nums = trimmed
    .split(/[\s,;]+/)
    .map((token) => Number(token))
    .filter((v) => Number.isFinite(v))
    .slice(0, 100)
    .map((v) => clamp(v, -20, 20));
  return nums.length > 0 ? nums : [1, 0];
}

export function buildScheduledLoraPayload(
  state: ScheduledLoraState,
  supportsClip: boolean,
): Record<string, unknown> | undefined {
  if (state.mode === "off") return undefined;
  const maxExtra = Math.max(0, 8 - (state.model ? 1 : 0));
  const extraSources = state.extraSources
    .filter((src) => Boolean(src.name))
    .slice(0, maxExtra)
    .map((src) => ({
      type: src.type === "checkpoint" ? "checkpoint" : "lora",
      name: src.name,
      model_strength: clamp(src.model_strength, -20, 20),
      clip_strength: supportsClip ? clamp(src.clip_strength, -20, 20) : 0,
    }));
  if (!state.model && extraSources.length === 0) return undefined;

  const start = clamp(state.start, 0, 0.99);
  const end = clamp(state.end, start + 0.01, 1);
  return {
    lora_hook_mode: state.mode,
    lora_hook_source_type: state.sourceType,
    lora_hook_model: state.model,
    lora_hook_model_strength: clamp(state.modelStrength, -20, 20),
    lora_hook_clip_strength: supportsClip ? clamp(state.clipStrength, -20, 20) : 0,
    lora_hook_schedule_clip: supportsClip ? Boolean(state.scheduleClip) : false,
    lora_hook_keyframes: JSON.stringify(normalizeKeyframes(state.keyframes)),
    lora_hook_interpolation: state.interpolation,
    lora_hook_start: start,
    lora_hook_end: end,
    lora_hook_strength_start: clamp(state.strengthStart, 0, 10),
    lora_hook_strength_end: clamp(state.strengthEnd, 0, 10),
    lora_hook_keyframe_count: Math.round(clamp(state.keyframeCount, 2, 100)),
    lora_hook_strengths: JSON.stringify(parseStrengthsList(state.strengthsText)),
    lora_hook_sources: JSON.stringify(extraSources),
  };
}

export function scheduledLoraFromReplay(
  replay: Record<string, unknown>,
): ScheduledLoraState | null {
  const modeRaw = replay.lora_hook_mode;
  if (
    modeRaw !== "off" &&
    modeRaw !== "keyframes" &&
    modeRaw !== "interpolated" &&
    modeRaw !== "floats"
  ) {
    return null;
  }

  let keyframes = DEFAULT_SCHEDULED_LORA.keyframes;
  if (typeof replay.lora_hook_keyframes === "string") {
    try {
      const parsed = JSON.parse(replay.lora_hook_keyframes);
      if (Array.isArray(parsed) && parsed.length > 0) {
        keyframes = normalizeKeyframes(
          parsed.map((item) => ({
            start: Number((item as { start?: unknown })?.start ?? 0),
            strength: Number((item as { strength?: unknown })?.strength ?? 1),
          })),
        );
      }
    } catch {
      // Keep default keyframes on malformed metadata.
    }
  }

  let strengthsText = DEFAULT_SCHEDULED_LORA.strengthsText;
  if (typeof replay.lora_hook_strengths === "string") {
    const parsed = parseStrengthsList(replay.lora_hook_strengths);
    strengthsText = parsed.join(", ");
  }

  let extraSources: ScheduledLoraExtraSource[] = [];
  if (typeof replay.lora_hook_sources === "string") {
    try {
      const parsed = JSON.parse(replay.lora_hook_sources);
      if (Array.isArray(parsed)) {
        extraSources = parsed
          .filter((item): item is Record<string, unknown> =>
            Boolean(item && typeof item === "object"),
          )
          .slice(0, 8)
          .map((item) => ({
            type: (item.type === "checkpoint" ? "checkpoint" : "lora") as ScheduledLoraSourceType,
            name: typeof item.name === "string" ? item.name : "",
            model_strength: typeof item.model_strength === "number" ? item.model_strength : 1.0,
            clip_strength: typeof item.clip_strength === "number" ? item.clip_strength : 0.0,
          }))
          .filter((item) => Boolean(item.name));
      }
    } catch {
      // Ignore malformed extra sources.
    }
  }

  const interpRaw = replay.lora_hook_interpolation;
  const interpolation: ScheduledLoraInterpolation =
    interpRaw === "ease_in" ||
    interpRaw === "ease_out" ||
    interpRaw === "ease_in_out" ||
    interpRaw === "linear"
      ? interpRaw
      : "linear";

  return {
    mode: modeRaw,
    sourceType: replay.lora_hook_source_type === "checkpoint" ? "checkpoint" : "lora",
    model: typeof replay.lora_hook_model === "string" ? replay.lora_hook_model : "",
    modelStrength:
      typeof replay.lora_hook_model_strength === "number"
        ? replay.lora_hook_model_strength
        : typeof replay.lora_hook_strength === "number"
          ? replay.lora_hook_strength
          : 1.0,
    clipStrength:
      typeof replay.lora_hook_clip_strength === "number" ? replay.lora_hook_clip_strength : 0.0,
    scheduleClip: Boolean(replay.lora_hook_schedule_clip),
    keyframes,
    interpolation,
    start: typeof replay.lora_hook_start === "number" ? replay.lora_hook_start : 0.0,
    end: typeof replay.lora_hook_end === "number" ? replay.lora_hook_end : 1.0,
    strengthStart:
      typeof replay.lora_hook_strength_start === "number" ? replay.lora_hook_strength_start : 1.0,
    strengthEnd:
      typeof replay.lora_hook_strength_end === "number" ? replay.lora_hook_strength_end : 0.0,
    keyframeCount:
      typeof replay.lora_hook_keyframe_count === "number" ? replay.lora_hook_keyframe_count : 5,
    strengthsText,
    extraSources,
  };
}
