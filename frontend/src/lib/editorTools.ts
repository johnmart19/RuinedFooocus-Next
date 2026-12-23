/** Plain names for the choices inside the Editor's tools; the server's own ids stay hidden. */
const TRANSFORMS: Record<string, string> = {
  resize: "Resize",
  crop: "Crop",
  "crop-to-mask": "Crop to the painted part",
  pad: "Add a border",
  rotate: "Turn",
  flip: "Mirror",
  straighten: "Straighten",
};
const FITS: Record<string, string> = {
  contain: "Fit inside",
  stretch: "Stretch",
  "center-crop": "Fill and cut the edges",
};
const FLIPS: Record<string, string> = { horizontal: "Left and right", vertical: "Top and bottom" };
const BORDERS: Record<string, string> = {
  transparent: "Transparent",
  color: "One color",
  mirror: "Mirrored edges",
};
const COLORS: Record<string, string> = {
  "text-overlay": "Write text on it",
  blend: "Blend with a second picture",
  transfer: "Take the colors of a second picture",
  quantize: "Fewer colors",
  morphology: "Thicken or thin shapes",
};
const MASKS: Record<string, string> = {
  grow: "Make larger or smaller",
  feather: "Fade out at the picture sides",
  color: "From one color",
  threshold: "Make it black and white",
  channel: "From a color channel",
  invert: "Swap inside and outside",
};
const BLENDS: Record<string, string> = {
  normal: "Normal",
  multiply: "Multiply",
  screen: "Screen",
  overlay: "Overlay",
  soft_light: "Soft light",
  difference: "Difference",
};
const TRANSFERS: Record<string, string> = {
  reinhard_lab: "Natural (Reinhard)",
  mkl_lab: "Closer to the second picture (MKL)",
  histogram: "Same color shares (histogram)",
};
const DITHERS: Record<string, string> = {
  none: "Hard edges",
  "floyd-steinberg": "Fine dots",
  "bayer-2": "Pattern 2x2",
  "bayer-4": "Pattern 4x4",
  "bayer-8": "Pattern 8x8",
  "bayer-16": "Pattern 16x16",
};
/** What happens when the model needs another picture size than the picture has. */
const RESIZES: Record<string, string> = {
  preserve: "Keep the picture's size",
  pad: "Add a border",
  crop: "Fill and cut the edges",
};
const PLACES: Record<string, string> = {
  top: "Top",
  bottom: "Bottom",
  left: "Left",
  center: "Center",
  right: "Right",
};
const SHAPES: Record<string, string> = {
  dilate: "Thicken bright shapes",
  erode: "Thin bright shapes",
  open: "Remove small bright spots",
  close: "Fill small dark gaps",
  gradient: "Only the outlines",
  top_hat: "Only small bright details",
  bottom_hat: "Only small dark details",
};
const CHANNELS: Record<string, string> = {
  red: "Red",
  green: "Green",
  blue: "Blue",
  alpha: "Transparency",
};
/** Ways to put a picture on a background. ComfyUI has more (CLEAR, SRC...); those give an
 * empty picture or ignore one of the two. */
const LAYERS: Record<string, string> = {
  SRC_OVER: "Normal",
  MULTIPLY: "Multiply",
  SCREEN: "Screen",
  OVERLAY: "Overlay",
  DARKEN: "Darken",
  LIGHTEN: "Lighten",
  ADD: "Add its light",
  SRC_ATOP: "Only on the background's shape",
  DST_OVER: "Behind the background",
  DST_OUT: "Cut its shape out of the background",
};
const SCALING: Record<string, string> = {
  bicubic: "Smooth (bicubic)",
  bilinear: "Soft (bilinear)",
  area: "For shrinking (area)",
  "nearest-exact": "Hard pixels (nearest)",
  "amd-fsr": "Sharp (AMD FSR)",
};
const TURNS: Record<string, string> = {
  "90 degrees": "90° to the right",
  "270 degrees": "90° to the left",
  "180 degrees": "Upside down (180°)",
};
/** What the Gallery calls a tool's result; it is saved with the tool's id as its model. */
const RESULTS: Record<string, string> = {
  "image-mask": "Make or change a mask",
  "image-transform": "Resize, crop, turn",
  "image-color": "Colors and text",
  "image-grid": "Image grid",
  "image-composite": "Put on a background",
  "image-curves": "RGB curves",
  "glsl-effect": "Picture effects",
  "image-blur": "Blur image",
  "image-sharpen": "Sharpen image",
  "adjust-brightness": "Adjust brightness",
  "adjust-contrast": "Adjust contrast",
  rembg: "Remove background",
  detect: "Detect objects (RT-DETR)",
  segment: "Segment (SAM)",
};
export const toolResult = (model: string): string => RESULTS[model] ?? "";

/** The Editor's other actions, as the history names them. */
const ACTIONS: Record<string, string> = {
  edit: "Change by prompt",
  "prompt-edit": "Change by prompt",
  img2img: "Change by prompt",
  inpaint: "Change the painted part",
  outpaint: "Add space around",
  upscale: "Enlarge",
  paint: "Brush",
  "restore-seedvr2": "Restore (SeedVR2)",
  "wevisone-detect": "Detect objects (WeVisOne)",
  "wevisone-matte": "Cut out finely (WeVisOne)",
  compose: "Put on a background",
};
export const stepName = (operation?: string): string =>
  ACTIONS[operation ?? ""] || RESULTS[operation ?? ""] || "Edited";

/** Red, green and blue as lines, dark or light enough for the theme. */
export const CHANNEL_COLORS = {
  red: "color-mix(in srgb, #ef4444 80%, var(--rf-text))",
  green: "color-mix(in srgb, #22c55e 70%, var(--rf-text))",
  blue: "color-mix(in srgb, #3b82f6 80%, var(--rf-text))",
} as const;

export interface HistoryStep {
  id: string;
  /** 0 is the original picture. */
  number: number;
  url: string;
  operation?: string;
}

interface StoredStep {
  artifact_id?: string;
  result_id?: string;
  parent_id?: string;
  operation?: string;
  url?: string;
  thumbnail_url?: string;
}

/** The pictures Undo and Redo reach, in order, and which one is shown. Results left behind
 * by an undo and a new run are still among `steps`; nothing leads to them any more. */
export function historyLine(snapshot: {
  steps?: StoredStep[];
  current: { artifact_id?: string };
  original: { artifact_id?: string };
  original_url?: string;
  can_redo: boolean;
}): { steps: HistoryStep[]; current: number } {
  const all = snapshot.steps ?? [];
  const back: StoredStep[] = [];
  let id = snapshot.current.artifact_id;
  for (let left = all.length; left > 0; left -= 1) {
    const step = all.find((item) => item.result_id === id);
    if (!step) break;
    back.unshift(step);
    id = step.parent_id;
  }
  const original = id === snapshot.original.artifact_id;
  const ahead: StoredStep[] = [];
  id = snapshot.current.artifact_id;
  for (let left = snapshot.can_redo ? all.length : 0; left > 0; left -= 1) {
    const step = all.findLast((item) => item.parent_id === id);
    if (!step) break;
    ahead.push(step);
    id = step.result_id;
  }
  const steps: HistoryStep[] = [...back, ...ahead].map((step, i) => ({
    id: step.result_id ?? String(i),
    number: i + 1,
    url: step.thumbnail_url || step.url || "",
    operation: step.operation,
  }));
  if (original) {
    steps.unshift({
      id: snapshot.original.artifact_id ?? "original",
      number: 0,
      url: snapshot.original_url ?? "",
    });
  }
  return { steps, current: back.length - (original ? 0 : 1) };
}

export const TOOL_CHOICES = {
  TRANSFORMS,
  FITS,
  RESIZES,
  FLIPS,
  BORDERS,
  COLORS,
  MASKS,
  BLENDS,
  TRANSFERS,
  DITHERS,
  PLACES,
  SHAPES,
  CHANNELS,
  LAYERS,
  SCALING,
  TURNS,
};

// "sdr-to-hdr" writes HDR files only and is chosen with the output format in Images.
/** ``ids`` as a list of choices with their names, in the order of ``names``; an id without a
 * name (a newer server) keeps its own at the end. */
export function namedChoices(
  ids: readonly string[] | undefined,
  names: Record<string, string>,
  t: (text: string) => string,
) {
  const known = Object.keys(names).filter((id) => !ids || ids.includes(id));
  const others = (ids ?? []).filter((id) => !(id in names));
  return [...known, ...others].map((value) => ({
    value,
    label: names[value] ? t(names[value]) : value,
  }));
}
