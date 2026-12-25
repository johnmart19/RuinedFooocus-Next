export interface MediaRef {
  path: string;
  url: string;
}

export interface ControlOptionsState {
  edge_low: number;
  edge_high: number;
  depth_preprocess: string;
  depth_model: string;
  depth_resolution: number;
  depth_lotus_model: string;
  depth_lotus_vae: string;
  union_type: string;
  inpaint_mode: "mask" | "outpaint";
  inpaint_denoise: number;
  inpaint_image: MediaRef | null;
  inpaint_mask: MediaRef | null;
  outpaint_left: number;
  outpaint_top: number;
  outpaint_right: number;
  outpaint_bottom: number;
  outpaint_feather: number;
}

export const DEFAULT_CONTROL_OPTIONS: ControlOptionsState = {
  edge_low: 0.2,
  edge_high: 0.8,
  depth_preprocess: "auto",
  depth_model: "auto",
  depth_resolution: 504,
  depth_lotus_model: "",
  depth_lotus_vae: "",
  union_type: "auto",
  inpaint_mode: "mask",
  inpaint_denoise: 1,
  inpaint_image: null,
  inpaint_mask: null,
  outpaint_left: 0,
  outpaint_top: 0,
  outpaint_right: 0,
  outpaint_bottom: 0,
  outpaint_feather: 32,
};

/** The Union's name for a guide RF makes; only for a ready-made one is it asked. */
const UNION_TYPES: Record<string, string> = {
  canny: "canny/lineart/anime_lineart/mlsd",
  depth: "depth",
  sketch: "hed/pidi/scribble/ted",
};

/** Request fields for the selected tool type and control recipe. */
export function controlPayload(
  state: ControlOptionsState,
  type: string | undefined,
  recipe: string,
): Record<string, unknown> | undefined {
  const result: Record<string, unknown> = {};
  if (type === "canny") {
    result.cn_edge_low = state.edge_low;
    result.cn_edge_high = state.edge_high;
  } else if (type === "depth") {
    result.cn_depth_preprocess = state.depth_preprocess;
    result.cn_depth_model = state.depth_model;
    result.cn_depth_resolution = state.depth_resolution;
    if (state.depth_model === "lotus") {
      result.cn_depth_lotus_model = state.depth_lotus_model;
      result.cn_depth_lotus_vae = state.depth_lotus_vae;
    }
  }
  if (recipe === "union") {
    result.control_union_type = UNION_TYPES[type ?? ""] ?? state.union_type;
  } else if (recipe === "alimama-inpaint") {
    result.control_inpaint_mode = state.inpaint_mode;
    result.control_inpaint_denoise = state.inpaint_denoise;
    if (state.inpaint_image) result.control_inpaint_image = state.inpaint_image.path;
    if (state.inpaint_mode === "mask" && state.inpaint_mask) {
      result.control_inpaint_mask = state.inpaint_mask.path;
    }
    if (state.inpaint_mode === "outpaint") {
      for (const edge of ["left", "top", "right", "bottom", "feather"] as const) {
        result[`control_outpaint_${edge}`] = state[`outpaint_${edge}`];
      }
    }
  }
  return Object.keys(result).length ? result : undefined;
}
