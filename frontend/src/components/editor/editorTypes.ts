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

/** Every tool, in the groups of the tool menu. */
export const TOOLS: Array<{ value: EditorAction; label: string; group: string }> = [
  { value: "edit", label: "Change by prompt", group: "AI Edit" },
  { value: "inpaint", label: "Change the painted part", group: "AI Edit" },
  { value: "outpaint", label: "Add space around", group: "AI Edit" },
  { value: "paint", label: "Paint on the picture", group: "AI Edit" },
  { value: "template", label: "ComfyUI workflow", group: "AI Edit" },
  { value: "rembg", label: "Remove background", group: "Mask & Cutout" },
  { value: "segment", label: "Segment (SAM)", group: "Mask & Cutout" },
  { value: "detect", label: "Detect objects (RT-DETR)", group: "Mask & Cutout" },
  { value: "wevisone-detect", label: "Detect objects (WeVisOne)", group: "Mask & Cutout" },
  { value: "wevisone-matte", label: "Cut out finely (WeVisOne)", group: "Mask & Cutout" },
  { value: "image-mask", label: "Make or change a mask", group: "Mask & Cutout" },
  { value: "upscale", label: "Enlarge", group: "Restore & Upscale" },
  { value: "restore-seedvr2", label: "Restore (SeedVR2)", group: "Restore & Upscale" },
  { value: "adjust-image", label: "Filters: sharpen, blur, light", group: "Adjust & Compose" },
  { value: "image-transform", label: "Resize, crop, turn", group: "Adjust & Compose" },
  { value: "image-color", label: "Colors and text", group: "Adjust & Compose" },
  { value: "compose", label: "Put on a background", group: "Adjust & Compose" },
  { value: "image-grid", label: "Image grid", group: "Adjust & Compose" },
];

export const WORKFLOW_STEP_TO_ACTION: Record<string, EditorAction> = {
  rembg: "rembg",
  "generate-background": "generate-background",
  compose: "compose",
  edit: "edit",
  upscale: "upscale",
};
