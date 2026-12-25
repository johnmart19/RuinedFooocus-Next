import { apiFetch, mediaUrl } from "@/api/client";
import { readWithProgress } from "@/lib/download";
import type { LightMessage } from "@/lib/lightModel.worker";

/** A 3D file ready to show. */
export interface ModelFile {
  bytes: ArrayBuffer;
  /** This is the light copy; the file itself has ``triangles``. */
  light: boolean;
  triangles?: number;
}

export type ModelStep = "read" | "make";

interface Facts {
  size: number;
  triangles: number | null;
  heavy: boolean;
  ready: boolean;
}

/** Copies being made, by file: the card, the viewer and Chat may ask for the same one. */
const making = new Map<string, { done: Promise<ArrayBuffer | null>; watchers: Set<Watcher> }>();
type Watcher = (step: ModelStep, share: number) => void;

const viewPath = (path: string, what = "") =>
  `/api/v1/media/model-view${what}?path=${encodeURIComponent(path)}`;

function makeLight(path: string, url: string, watch: Watcher): Promise<ArrayBuffer | null> {
  const known = making.get(path);
  if (known) {
    known.watchers.add(watch);
    return known.done;
  }
  const watchers = new Set([watch]);
  const done = new Promise<ArrayBuffer | null>((resolve, reject) => {
    const worker = new Worker(new URL("./lightModel.worker.ts", import.meta.url), {
      type: "module",
    });
    worker.onmessage = (event: MessageEvent<LightMessage>) => {
      const message = event.data;
      if (message.step === "done") {
        worker.terminate();
        resolve(message.bytes);
      } else for (const one of watchers) one(message.step, message.share);
    };
    worker.onerror = (event) => {
      worker.terminate();
      reject(new Error(event.message || "The worker stopped."));
    };
    worker.postMessage(url);
  })
    .then((bytes) => {
      // Kept for the next time; showing it does not wait for that.
      if (bytes)
        void apiFetch(viewPath(path), {
          method: "POST",
          headers: { "Content-Type": "model/gltf-binary" },
          body: bytes.slice(0),
        }).catch(() => {});
      return bytes;
    })
    .catch(() => null)
    .finally(() => making.delete(path));
  making.set(path, { done, watchers });
  return done;
}

/**
 * The bytes to show for a 3D file. A large GLB comes as its light copy, made once (in a
 * worker, a few seconds) and kept by the backend; ``full`` asks for the file itself.
 */
export async function modelFile(
  url: string,
  path: string,
  ext: string,
  watch: Watcher,
  full = false,
): Promise<ModelFile> {
  const facts =
    path && ext === "glb" ? await apiFetch<Facts>(viewPath(path)).catch(() => null) : null;
  const triangles = facts?.triangles ?? undefined;
  if (facts?.heavy && !full) {
    if (facts.ready) {
      try {
        const kept = await readWithProgress(mediaUrl(viewPath(path, "/file")), (share) =>
          watch("read", share),
        );
        return { bytes: kept, light: true, triangles };
      } catch {
        // Cleared meanwhile: made again below.
      }
    }
    const light = await makeLight(path, url, watch);
    // Others may show the same copy: three.js reads it without changing it.
    if (light) return { bytes: light, light: true, triangles };
  }
  const bytes = await readWithProgress(url, (share) => watch("read", share));
  return { bytes, light: false, triangles };
}

let ahead: Promise<unknown> = Promise.resolve();
const seen = new Set<string>();

/** Make the light copy of a large GLB before anyone opens it: one file at a time, when
 * the page has nothing else to do. */
export function prepareModel(path: string, url: string) {
  if (seen.has(path) || !path.toLowerCase().endsWith(".glb")) return;
  seen.add(path);
  ahead = ahead.then(async () => {
    const facts = await apiFetch<Facts>(viewPath(path)).catch(() => null);
    if (!facts?.heavy || facts.ready) return;
    await makeLight(path, mediaUrl(url), () => {});
  });
}
