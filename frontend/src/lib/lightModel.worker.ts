/** Makes the light copy of a large GLB beside the page, so that nothing stops there. */
import { MeshoptSimplifier } from "three/addons/libs/meshopt_simplifier.module.js";

import { readWithProgress } from "@/lib/download";
import {
  joined,
  lighten,
  slices,
  type Shrink,
  type Simplify,
  type Surface,
} from "@/lib/lightModel";

/** "read" and "make" say how far (0 to 1); then the finished copy, or none. */
export type LightMessage =
  { step: "read" | "make"; share: number } | { step: "done"; bytes: ArrayBuffer | null };

const tell = (message: LightMessage, transfer: Transferable[] = []) =>
  self.postMessage(message, { transfer });

const shrink: Shrink = async (data, mimeType, largest, alpha) => {
  const bitmap = await createImageBitmap(new Blob([data as BlobPart], { type: mimeType }), {
    colorSpaceConversion: "none",
    premultiplyAlpha: "none",
  });
  const scale = Math.min(1, largest / Math.max(bitmap.width, bitmap.height));
  if (scale === 1 && data.byteLength < 2_000_000) {
    bitmap.close();
    return null;
  }
  const canvas = new OffscreenCanvas(
    Math.max(1, Math.round(bitmap.width * scale)),
    Math.max(1, Math.round(bitmap.height * scale)),
  );
  const context = canvas.getContext("2d", { alpha });
  if (!context) return null;
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const blob = await canvas.convertToBlob(
    alpha ? { type: "image/png" } : { type: "image/jpeg", quality: 0.92 },
  );
  return { data: new Uint8Array(await blob.arrayBuffer()), mimeType: blob.type };
};

/** Simplifies here. In a slice the cut edges stay as they are, so that slices still meet. */
const simplifyHere = (surface: Surface, slice: boolean) =>
  MeshoptSimplifier.simplifyWithAttributes(
    surface.indices,
    surface.places,
    3,
    surface.attributes,
    surface.weights.length,
    surface.weights,
    null,
    surface.target,
    1, // Down to the number asked for, however coarse that is.
    // Not "Permissive": it joins corners across the edges of the texture's islands, and
    // such a triangle shows whatever lies between them.
    slice ? ["LockBorder"] : [],
  )[0];

/** Two million triangles take one processor core 8 seconds: slices share the work. */
const simplify: Simplify = async (surface) => {
  const cores = (navigator.hardwareConcurrency || 2) - 2;
  const count = Math.floor(Math.min(8, cores, surface.indices.length / 6e5));
  if (count < 2 || typeof Worker === "undefined") return simplifyHere(surface, false);
  const parts = slices(surface, count, MeshoptSimplifier.compactMesh);
  try {
    return joined(await inHelpers(parts));
  } catch (error) {
    // Slower, but the viewer gets its light copy.
    console.warn("A 3D model is made lighter on one core:", error);
    return simplifyHere(surface, false);
  }
};

/** Each slice in a worker of its own. They get this worker's code as a blob: loaded from
 * inside a worker, its file was refused, and no large model ever got a light copy. */
const inHelpers = async (parts: ReturnType<typeof slices>) => {
  const code = await (await fetch(self.location.href)).blob();
  const address = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
  const helpers: Worker[] = [];
  try {
    return await Promise.all(
      parts.map(
        ({ corners, ...slice }) =>
          new Promise<{ kept: Uint32Array; corners: Uint32Array }>((resolve, reject) => {
            const helper = new Worker(address, { type: "module" });
            helpers.push(helper);
            helper.onmessage = (event: MessageEvent<Uint32Array>) =>
              resolve({ kept: event.data, corners });
            helper.onerror = (event) => reject(new Error(event.message || "A helper stopped."));
            helper.postMessage(slice);
          }),
      ),
    );
  } finally {
    for (const helper of helpers) helper.terminate();
    URL.revokeObjectURL(address);
  }
};

/** From the page: the file's address. From another of these workers: a slice. */
self.onmessage = async (event: MessageEvent<string | Surface>) => {
  await MeshoptSimplifier.ready;
  if (typeof event.data !== "string") {
    self.postMessage(simplifyHere(event.data, true));
    return;
  }
  try {
    const bytes = await readWithProgress(event.data, (share) => tell({ step: "read", share }));
    tell({ step: "make", share: 0 });
    const compact = MeshoptSimplifier.compactMesh;
    const light = await lighten(bytes, simplify, compact, shrink, (share) =>
      tell({ step: "make", share }),
    );
    tell({ step: "done", bytes: light }, light ? [light] : []);
  } catch (error) {
    console.error("The light copy of a 3D model was not made:", error);
    tell({ step: "done", bytes: null });
  }
};
