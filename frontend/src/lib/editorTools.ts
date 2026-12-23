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

export const TOOL_CHOICES = {
  TRANSFORMS,
  FITS,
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
