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

export const TOOL_CHOICES = { TRANSFORMS, FITS, FLIPS, BORDERS, COLORS, MASKS };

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
