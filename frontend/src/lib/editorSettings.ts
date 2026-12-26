/** What the Editor's tools are set to, the request each one sends, and what it still needs. */
export interface Picture {
  path: string;
  url: string;
}

export interface Sides {
  top: number;
  bottom: number;
  left: number;
  right: number;
}

export interface Margins extends Sides {
  feather: number;
}

export const ADJUST = {
  type: "glsl-effect",
  effect: "vibrance",
  amount: 0.35,
  levels: 6,
  gamma: 1.0,
  black: 0.0,
  white: 1.0,
  radius: 4,
  sigma: 1.5,
  strength: 0.6,
  factor: 1.1,
  masked: false,
};
export type AdjustSettings = typeof ADJUST;

export const COMPOSE = {
  background: null as Picture | null,
  mode: "SRC_OVER",
  x: 0,
  y: 0,
  width: 0,
  height: 0,
  /** Paint where the overlay shows; unpainted areas keep the background. */
  masked: false,
};
export type ComposeSettings = typeof COMPOSE;

export const GRID = {
  images: [] as Picture[],
  columns: 2,
  cellWidth: 512,
  cellHeight: 512,
  padding: 8,
};
export type GridSettings = typeof GRID;

export const TRANSFORM = {
  operation: "resize",
  // 0: the picture's own size, so that Run never shrinks it unasked.
  width: 0,
  height: 0,
  x: 0,
  y: 0,
  fit: "contain",
  interpolation: "bicubic",
  rotation: "90 degrees",
  flip: "horizontal",
  angle: 0,
  paddingStyle: "transparent",
  paddingColor: "#000000",
};
export type TransformSettings = typeof TRANSFORM;

export const COLOR = {
  operation: "text-overlay",
  blendMode: "normal",
  blendFactor: 0.5,
  transferMethod: "reinhard_lab",
  transferStrength: 1.0,
  reference: null as Picture | null,
  colors: 64,
  dither: "none",
  text: "",
  textPosition: "bottom",
  textAlign: "center",
  textColor: "#FFFFFF",
  textSize: 5,
  morphology: "erode",
  kernel: 3,
};
export type ColorSettings = typeof COLOR;

export const MASK = {
  operation: "grow",
  expand: 16,
  tapered: true,
  margins: { left: 64, top: 64, right: 64, bottom: 64 } as Sides,
  channel: "alpha",
  color: "#000000",
  tolerance: 32,
  threshold: 0.5,
  invert: false,
};
export type MaskSettings = typeof MASK;

/** Detect and segment. */
export const VISION = {
  detectClass: "all",
  detectMaxCount: 100,
  threshold: 0.5,
  // SAM prompts: points, boxes drawn on the image, or text categories (SAM 3).
  segmentBy: "points" as "points" | "boxes" | "text",
  segmentText: "",
  segmentIndividual: false,
  segmentOutput: "cutout" as "cutout" | "mask",
  segmentRefine: 2,
};
export type VisionSettings = typeof VISION;

export const WEVISONE = {
  query: "person",
  maxLength: 4096,
  output: "cutout" as "cutout" | "mask" | "overlay",
};
export type WeVisOneSettings = typeof WEVISONE;

/** Color and channel read the picture; the other mask tools work on what is painted. */
export const maskIsPainted = (operation: string): boolean =>
  operation !== "color" && operation !== "channel";

/** The size a resize or crop gives: a crop's own size ends at the picture's edge, wherever
 * it starts. */
export function transformSize(
  s: TransformSettings,
  frame: { width: number; height: number } | undefined,
) {
  const cropped = s.operation === "crop";
  return {
    width: s.width || Math.max(1, (frame?.width || 1024) - (cropped ? s.x : 0)),
    height: s.height || Math.max(1, (frame?.height || 1024) - (cropped ? s.y : 0)),
  };
}

export const adjustOptions = (s: AdjustSettings) => ({
  utility_type: s.type,
  shader_effect: s.effect,
  shader_amount: s.amount,
  shader_levels: s.levels,
  shader_gamma: s.gamma,
  shader_black: s.black,
  shader_white: s.white,
  filter_radius: s.radius,
  filter_sigma: s.sigma,
  filter_strength: s.strength,
  filter_factor: s.factor,
});

export const composeOptions = (s: ComposeSettings, mask: string | null) => ({
  background_path: s.background?.path,
  composition_mode: s.mode,
  composition_x: s.x,
  composition_y: s.y,
  composition_width: s.width,
  composition_height: s.height,
  ...(s.masked ? { composition_mask: mask } : {}),
});

export const gridOptions = (s: GridSettings) => ({
  grid_paths: s.images.map((image) => image.path),
  grid_columns: s.columns,
  grid_cell_width: s.cellWidth,
  grid_cell_height: s.cellHeight,
  grid_padding: s.padding,
});

export function transformOptions(
  s: TransformSettings,
  frame: { width: number; height: number } | undefined,
  margins: Margins,
) {
  const { width, height } = transformSize(s, frame);
  return {
    transform_operation: s.operation,
    transform_width: width,
    transform_height: height,
    transform_x: s.x,
    transform_y: s.y,
    transform_fit: s.fit,
    transform_interpolation: s.interpolation,
    transform_rotation: s.rotation,
    transform_flip: s.flip,
    transform_angle: s.angle,
    transform_padding_style: s.paddingStyle,
    transform_padding_color: s.paddingColor,
    transform_left: margins.left,
    transform_top: margins.top,
    transform_right: margins.right,
    transform_bottom: margins.bottom,
    transform_feather: margins.feather,
  };
}

export const colorOptions = (s: ColorSettings) => ({
  color_operation: s.operation,
  color_blend_mode: s.blendMode,
  color_blend_factor: s.blendFactor,
  color_transfer_method: s.transferMethod,
  color_transfer_strength: s.transferStrength,
  ...(s.reference ? { color_reference: s.reference.path } : {}),
  color_quantize_colors: s.colors,
  color_quantize_dither: s.dither,
  color_text: s.text,
  color_text_position: s.textPosition,
  color_text_align: s.textAlign,
  color_text_color: s.textColor,
  color_text_font_size: s.textSize,
  color_morphology_operation: s.morphology,
  color_morphology_kernel: s.kernel,
});

export const maskOptions = (s: MaskSettings) => ({
  mask_operation: s.operation,
  mask_expand: s.expand,
  mask_tapered_corners: s.tapered,
  mask_left: s.margins.left,
  mask_top: s.margins.top,
  mask_right: s.margins.right,
  mask_bottom: s.margins.bottom,
  mask_channel: s.channel,
  mask_color: s.color,
  mask_color_tolerance: s.tolerance,
  mask_threshold: s.threshold,
  // Swapping twice would give the same mask.
  mask_invert: s.invert && s.operation !== "invert",
});

interface Point {
  x: number;
  y: number;
  positive: boolean;
}

export function segmentOptions(s: VisionSettings, points: Point[], boxes: unknown[]) {
  const placed = (positive: boolean) =>
    JSON.stringify(
      s.segmentBy === "points"
        ? points.filter((p) => p.positive === positive).map(({ x, y }) => ({ x, y }))
        : [],
    );
  return {
    segment_positive_points: placed(true),
    segment_negative_points: placed(false),
    segment_output: s.segmentOutput,
    segment_refine_iterations: s.segmentRefine,
    vision_threshold: s.threshold,
    ...(s.segmentBy === "boxes" ? { segment_boxes: JSON.stringify(boxes) } : {}),
    ...(s.segmentBy === "text" ? { segment_text: s.segmentText.trim() } : {}),
    ...(s.segmentBy !== "points"
      ? {
          // SAM's most: it only refused a request for more, and never chose fewer.
          segment_max_instances: 64,
          segment_individual_masks: s.segmentIndividual,
        }
      : {}),
  };
}

/** Why a tool can't run yet, or null: said above Run instead of after the click. */
export function toolProblem(
  action: string,
  now: {
    mask: string | null;
    /** The model chosen for a tool that brings its own; "" while none is installed. */
    toolModel: string;
    workflow: { missingImages: number } | null;
    vision: VisionSettings;
    points: unknown[];
    boxes: unknown[];
    wevisone: WeVisOneSettings;
    margins: Margins;
    compose: ComposeSettings;
    /** A guided workflow made a background, used when none is chosen. */
    madeBackground: boolean;
    grid: GridSettings;
    transform: TransformSettings;
    color: ColorSettings;
    maskSettings: MaskSettings;
  },
): string | null {
  const { vision, margins, mask } = now;
  switch (action) {
    case "template":
      if (!now.workflow) return "Choose a ComfyUI workflow.";
      return now.workflow.missingImages > 0 ? "Choose the workflow's other images first." : null;
    case "inpaint":
      return mask ? null : "Paint over the place in the picture first.";
    case "restore-seedvr2":
    case "detect":
      return now.toolModel ? null : "Choose a model first.";
    case "segment":
      if (!now.toolModel) return "Choose a model first.";
      if (vision.segmentBy === "points" && !now.points.length)
        return "Click on the image to place at least one include or exclude point.";
      if (vision.segmentBy === "boxes" && !now.boxes.length)
        return "Draw at least one box on the image.";
      if (vision.segmentBy === "text" && !vision.segmentText.trim())
        return "Describe what to segment, for example person:2, dog.";
      return null;
    case "wevisone-detect":
    case "wevisone-matte":
      if (!now.toolModel) return "Choose a model first.";
      return now.wevisone.query.trim()
        ? null
        : "Enter a subject description or object label first.";
    case "outpaint":
      return margins.top + margins.bottom + margins.left + margins.right > 0
        ? null
        : "Set at least one outpaint border margin above 0.";
    case "compose":
      if (!now.compose.background && !now.madeBackground)
        return "Choose or upload a background image first.";
      return now.compose.masked && !mask
        ? "Paint where the overlay should show, or turn the mask off."
        : null;
    case "image-grid":
      return now.grid.images.length ? null : "Add at least one more picture for a grid.";
    case "image-transform":
      return now.transform.operation === "crop-to-mask" && !mask
        ? "Paint over the part to keep. The picture is cropped to it."
        : null;
    case "image-color":
      return ["blend", "transfer"].includes(now.color.operation) && !now.color.reference
        ? "Choose the second picture first."
        : null;
    case "image-mask":
      return maskIsPainted(now.maskSettings.operation) && !mask
        ? "Paint the mask in the picture first."
        : null;
    default:
      return null;
  }
}
