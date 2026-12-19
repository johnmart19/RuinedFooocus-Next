import type { BootstrapPayload, ChoiceOption } from "../api/types.ts";

/** A file handed from one workspace to another. */
export interface HandoffFile {
  path: string;
  url?: string;
  filename?: string;
}

const IMAGE = /\.(png|jpe?g|webp|bmp|tiff?|avif|heic|jxl)$/i;
const VIDEO = /\.(mp4|webm|mov|mkv|avi)$/i;
/** Meshes a texturing workflow can paint (not splats, point clouds or CAD files). */
const MESH = /\.(glb|gltf|obj|fbx|stl|3mf|ply)$/i;

/** The kind of file a handoff button deals with, from its name. */
export function handoffKind(file: HandoffFile, kind?: string): "image" | "video" | "mesh" | null {
  const name = (file.filename || file.path).split("?")[0];
  if (kind === "3d" || (!kind && MESH.test(name))) return MESH.test(name) ? "mesh" : null;
  if (kind === "video" || (!kind && VIDEO.test(name))) return VIDEO.test(name) ? "video" : null;
  if (!kind || kind === "image") return IMAGE.test(name) ? "image" : null;
  return null;
}

/** Installed models of a workspace that take a picture as their input. */
export function imageInputModels(
  bootstrap: Pick<BootstrapPayload, "checkpoints"> | null | undefined,
  workspace: "3d" | "video",
): ChoiceOption[] {
  const models = (bootstrap?.checkpoints || []).filter(
    (c) => c.kind === workspace && (c.accepts?.includes("image") || c.needs?.includes("image")),
  );
  // A model made for a picture (image-to-3D, image-to-video) first.
  return [
    ...models.filter((c) => c.needs?.includes("image")),
    ...models.filter((c) => !c.needs?.includes("image")),
  ];
}

/** The workflow a "Texture" handoff selects: UltraTex, else the first one that
 * textures (by its task or title). */
export function textureWorkflow<T extends { template: string; title: string; tasks: string[] }>(
  workflows: T[],
): T | undefined {
  return (
    workflows.find((w) => /ultratex/i.test(w.template)) ??
    workflows.find((w) => w.tasks.some((task) => /textur/i.test(task)) || /textur/i.test(w.title))
  );
}

/** The file path behind a media URL (`/api/v1/media/file?path=...`), or the
 * value itself when it is already a path. */
export function pathFromMediaUrl(src: string): string {
  if (!src) return "";
  if (src.includes("path=")) {
    try {
      const value = new URL(src, "http://localhost").searchParams.get("path");
      if (value) return value;
    } catch {
      // not a URL: a path
    }
  }
  return /^(https?:|data:|blob:)/.test(src) || src.startsWith("/api/") ? "" : src;
}
