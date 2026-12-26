import type { CurvesState } from "@/components/editor/CurvesEditor";
import type { MediaKind } from "@/components/editor/MediaEditor";

export const createDefaultCurves = (): CurvesState => ({
  curve_master: [
    [0, 0],
    [1, 1],
  ],
  curve_red: [
    [0, 0],
    [1, 1],
  ],
  curve_green: [
    [0, 0],
    [1, 1],
  ],
  curve_blue: [
    [0, 0],
    [1, 1],
  ],
});

export type EditorAction =
  | "edit"
  | "inpaint"
  | "outpaint"
  | "paint"
  | "upscale"
  | "rembg"
  | "detect"
  | "segment"
  | "wevisone-detect"
  | "wevisone-matte"
  | "restore-seedvr2"
  | "adjust-image"
  | "compose"
  | "generate-background"
  | "image-grid"
  | "image-transform"
  | "image-color"
  | "image-mask"
  | "template";

// Files the media editor opens instead of the image editor, by suffix.
const MEDIA_SUFFIXES: Record<string, MediaKind> = Object.fromEntries([
  ...["mp4", "webm", "mov", "mkv", "avi", "gif"].map((s) => [s, "video" as const]),
  ...["flac", "mp3", "opus", "ogg", "wav", "m4a"].map((s) => [s, "audio" as const]),
  ...["glb", "gltf", "obj", "ply", "stl", "fbx", "3mf", "spz", "splat", "ksplat", "sog"].map(
    (s) => [s, "3d" as const],
  ),
]);

export const mediaKindOf = (path: string): MediaKind | null =>
  MEDIA_SUFFIXES[path.split("?")[0].split(".").pop()?.toLowerCase() || ""] ?? null;

/** What Upload takes: pictures, and the media files the media editor opens. */
export const UPLOADS = `image/*,video/*,audio/*,${Object.keys(MEDIA_SUFFIXES)
  .filter((s) => MEDIA_SUFFIXES[s] === "3d")
  .map((s) => "." + s)
  .join(",")}`;

/** Every tool, in the groups of the tool menu, with a sentence on what it does. */
export const TOOLS: Array<{
  value: EditorAction;
  label: string;
  group: string;
  detail: string;
}> = [
  {
    value: "edit",
    label: "Change by prompt",
    group: "Change with AI",
    detail: "Changes the whole picture as you describe it.",
  },
  {
    value: "inpaint",
    label: "Change the painted part",
    group: "Change with AI",
    detail: "Changes only what you paint over.",
  },
  {
    value: "outpaint",
    label: "Add space around",
    group: "Change with AI",
    detail: "Continues the picture beyond its edges.",
  },
  {
    value: "template",
    label: "ComfyUI workflow",
    group: "Change with AI",
    detail: "Runs one of ComfyUI's own workflows on your picture.",
  },
  {
    value: "rembg",
    label: "Remove background",
    group: "Cut out and select",
    detail: "Keeps what stands out most and makes the rest transparent.",
  },
  {
    value: "segment",
    label: "Cut out what you point at",
    group: "Cut out and select",
    detail: "Click it, draw a box or name it, for a cutout or a mask (SAM).",
  },
  {
    value: "wevisone-matte",
    label: "Cut out what you describe",
    group: "Cut out and select",
    detail: "With fine edges, such as hair (WeVisOne).",
  },
  {
    value: "detect",
    label: "Find everyday things",
    group: "Cut out and select",
    detail: "Draws a box around each person, animal or object (RT-DETR).",
  },
  {
    value: "wevisone-detect",
    label: "Find what you describe",
    group: "Cut out and select",
    detail: "Draws a box around each thing you name (WeVisOne).",
  },
  {
    value: "image-mask",
    label: "Make or change a mask",
    group: "Cut out and select",
    detail: "A mask marks the part that another tool may change.",
  },
  {
    value: "upscale",
    label: "Enlarge",
    group: "Larger and sharper",
    detail: "The same picture with more pixels, in seconds.",
  },
  {
    value: "restore-seedvr2",
    label: "Repair a blurry picture",
    group: "Larger and sharper",
    detail: "Brings back detail in a blurry or damaged picture (SeedVR2).",
  },
  {
    value: "adjust-image",
    label: "Filters: sharpen, blur, light",
    group: "Size, colors and layout",
    detail: "Also contrast, colors, picture effects and RGB curves.",
  },
  {
    value: "image-transform",
    label: "Resize, crop, turn",
    group: "Size, colors and layout",
    detail: "Also mirrors, straightens and adds a border.",
  },
  {
    value: "image-color",
    label: "Colors and text",
    group: "Size, colors and layout",
    detail: "Writes text, takes the colors of another picture or uses fewer colors.",
  },
  {
    value: "paint",
    label: "Paint on the picture",
    group: "Size, colors and layout",
    detail: "Draw on it with a brush in any color.",
  },
  {
    value: "compose",
    label: "Put on a background",
    group: "Size, colors and layout",
    detail: "Lays your picture on top of another one.",
  },
  {
    value: "image-grid",
    label: "Image grid",
    group: "Size, colors and layout",
    detail: "Joins several pictures into one sheet.",
  },
];

export const WORKFLOW_STEP_TO_ACTION: Record<string, EditorAction> = {
  rembg: "rembg",
  "generate-background": "generate-background",
  compose: "compose",
  edit: "edit",
  upscale: "upscale",
};
