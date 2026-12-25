import { apiFetch, mediaUrl } from "@/api/client";
import { modelFile } from "@/lib/modelFile";

/** Pictures made in this window, by model path, so a card shows at once next time. */
const made = new Map<string, string>();
let queue: Promise<unknown> = Promise.resolve();

/**
 * A still picture of a 3D model for its Gallery card, made once and kept with the cache.
 * The backend draws it from the file. Only what the backend cannot read (Gaussian splats,
 * compressed models) is opened here in the 3D viewer, off screen, one at a time.
 */
export function model3dPoster(path: string, url: string, filename: string): Promise<string | null> {
  const known = made.get(path);
  if (known) return Promise.resolve(known);
  const job = queue.then(() => render(path, url, filename));
  queue = job.catch(() => null);
  return job;
}

async function render(path: string, url: string, filename: string): Promise<string | null> {
  try {
    const { made: drawn } = await apiFetch<{ made: boolean }>("/api/v1/media/model-poster", {
      method: "POST",
      body: JSON.stringify({ path }),
    });
    if (drawn) {
      const saved = mediaUrl(path, { thumb: true });
      made.set(path, saved);
      return saved;
    }
  } catch {
    return null;
  }
  const ext = (filename.toLowerCase().split(".").pop() || "").trim();
  const canvas = document.createElement("canvas");
  canvas.width = 384;
  canvas.height = 384;
  canvas.style.cssText = "position:fixed;left:-10000px;top:0;width:384px;height:384px";
  document.body.appendChild(canvas);
  try {
    const { mountViewer } = await import("@/components/media/model3dScene");
    const address = mediaUrl(url);
    const { bytes } = await modelFile(address, path, ext, () => {});
    const viewer = await mountViewer(canvas, bytes, address, ext, () => false);
    // A model drawn without its textures (GPU memory full) is no picture to keep.
    if (!viewer || viewer.memoryFull) {
      viewer?.dispose();
      return null;
    }
    // Let splat sorting and textures settle for a few frames.
    await new Promise((resolve) => window.setTimeout(resolve, 400));
    const image = viewer.snapshot();
    viewer.dispose();
    made.set(path, image);
    void apiFetch("/api/v1/media/poster", {
      method: "POST",
      body: JSON.stringify({ path, image }),
    }).catch(() => {});
    return image;
  } catch {
    return null;
  } finally {
    canvas.remove();
  }
}
