/**
 * A light copy of a large GLB for looking at: fewer triangles and smaller pictures. The
 * file itself never changes. Runs in a worker (lightModel.worker.ts); no page or three.js
 * parts here, so that tests can run it too.
 */
import type { MeshoptSimplifier } from "meshoptimizer/simplifier";

type Compact = (typeof MeshoptSimplifier)["compactMesh"];

/** A surface to simplify: corner indices, places (3 each) and what else counts as shape. */
export interface Surface {
  indices: Uint32Array;
  places: Float32Array;
  attributes: Float32Array;
  /** One weight for each number a corner has in ``attributes``. */
  weights: number[];
  target: number;
}
/** The indices that are left, of the same corners. */
export type Simplify = (surface: Surface) => Promise<Uint32Array>;

/** Triangles of a light copy: the outline stays smooth when the model fills the screen. */
const LIGHT_TRIANGLES = 200_000;

/** The largest side of each kind of picture in a light copy. */
const LIGHT_PIXELS = { colour: 4096, normal: 2048, other: 1024 } as const;
type PictureKind = keyof typeof LIGHT_PIXELS;

interface Accessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  count: number;
  type: string;
  min?: number[];
  max?: number[];
  sparse?: unknown;
}
interface BufferView {
  buffer: number;
  byteOffset?: number;
  byteLength: number;
  byteStride?: number;
  target?: number;
}
interface Primitive {
  attributes: Record<string, number>;
  indices?: number;
  mode?: number;
  targets?: unknown[];
  extensions?: Record<string, unknown>;
}
interface TextureRef {
  index: number;
}
interface Gltf {
  accessors?: Accessor[];
  bufferViews?: BufferView[];
  buffers?: Array<{ byteLength: number; uri?: string }>;
  meshes?: Array<{ primitives: Primitive[] }>;
  images?: Array<{ bufferView?: number; mimeType?: string; uri?: string }>;
  textures?: Array<{ source?: number; extensions?: Record<string, { source?: number }> }>;
  materials?: Array<{
    alphaMode?: string;
    normalTexture?: TextureRef;
    emissiveTexture?: TextureRef;
    pbrMetallicRoughness?: { baseColorTexture?: TextureRef };
  }>;
  extensionsUsed?: string[];
  extensionsRequired?: string[];
  asset?: Record<string, unknown>;
  [key: string]: unknown;
}

const WIDTH: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
const BYTES: Record<number, number> = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const FLOAT = 5126;

export function readGlb(bytes: ArrayBuffer): { gltf: Gltf; binary: Uint8Array } | null {
  const view = new DataView(bytes);
  if (bytes.byteLength < 28 || view.getUint32(0, true) !== 0x46546c67) return null;
  const length = view.getUint32(12, true);
  if (view.getUint32(16, true) !== 0x4e4f534a) return null;
  const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, length))) as Gltf;
  const start = 20 + length;
  if (start + 8 > bytes.byteLength || view.getUint32(start + 4, true) !== 0x004e4942) return null;
  return { gltf, binary: new Uint8Array(bytes, start + 8, view.getUint32(start, true)) };
}

export function writeGlb(gltf: Gltf, binary: Uint8Array): ArrayBuffer {
  const text = new TextEncoder().encode(JSON.stringify(gltf));
  const json = Math.ceil(text.length / 4) * 4;
  const data = Math.ceil(binary.length / 4) * 4;
  const file = new ArrayBuffer(28 + json + data);
  const view = new DataView(file);
  const bytes = new Uint8Array(file);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, file.byteLength, true);
  view.setUint32(12, json, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + json).set(text, 20);
  view.setUint32(20 + json, data, true);
  view.setUint32(24 + json, 0x004e4942, true);
  bytes.set(binary, 28 + json);
  return file;
}

/** An accessor's values packed one after another, as the bytes they are. */
function packed(gltf: Gltf, binary: Uint8Array, index: number): Uint8Array | null {
  const accessor = gltf.accessors?.[index];
  const view = accessor?.bufferView === undefined ? null : gltf.bufferViews?.[accessor.bufferView];
  if (!accessor || !view || accessor.sparse || !WIDTH[accessor.type]) return null;
  const size = WIDTH[accessor.type] * BYTES[accessor.componentType];
  const stride = view.byteStride || size;
  const from = (view.byteOffset || 0) + (accessor.byteOffset || 0);
  if (from + stride * (accessor.count - 1) + size > binary.length) return null;
  // Copied also when packed already: typed arrays need an even start.
  if (stride === size) return binary.slice(from, from + size * accessor.count);
  const result = new Uint8Array(size * accessor.count);
  for (let i = 0; i < accessor.count; i++)
    result.set(binary.subarray(from + i * stride, from + i * stride + size), i * size);
  return result;
}

const floats = (bytes: Uint8Array) =>
  new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);

/** What each picture of the file is for; the strictest use decides its size. */
function pictureKinds(gltf: Gltf): Map<number, PictureKind> {
  const kinds = new Map<number, PictureKind>();
  const image = (ref?: TextureRef) => {
    const texture = ref && gltf.textures?.[ref.index];
    if (!texture) return undefined;
    // The first picture is number 0.
    return (
      texture.source ??
      Object.values(texture.extensions || {}).find((e) => e.source !== undefined)?.source
    );
  };
  for (const material of gltf.materials || []) {
    const normal = image(material.normalTexture);
    if (normal !== undefined && !kinds.has(normal)) kinds.set(normal, "normal");
    for (const ref of [material.pbrMetallicRoughness?.baseColorTexture, material.emissiveTexture]) {
      const colour = image(ref);
      if (colour !== undefined) kinds.set(colour, "colour");
    }
  }
  return kinds;
}

/** Picture bytes made smaller, or null to keep them as they are. */
export type Shrink = (
  data: Uint8Array,
  mimeType: string,
  largest: number,
  alpha: boolean,
) => Promise<{ data: Uint8Array; mimeType: string } | null>;

/**
 * The light copy, or null for a file this leaves alone (compressed, with separate files,
 * or nothing to gain). Corners are only left out, never moved, so skeletons and
 * animations stay right.
 */
export async function lighten(
  bytes: ArrayBuffer,
  simplify: Simplify,
  compact: Compact,
  shrink: Shrink,
  onProgress: (share: number) => void = () => {},
  most = LIGHT_TRIANGLES,
): Promise<ArrayBuffer | null> {
  const read = readGlb(bytes);
  if (!read) return null;
  const { gltf, binary } = read;
  if (
    gltf.extensionsRequired?.some((name) => /draco|meshopt|basisu|quantization/i.test(name)) ||
    gltf.buffers?.length !== 1 ||
    gltf.buffers[0].uri ||
    gltf.images?.some((image) => image.bufferView === undefined)
  )
    return null;
  const parts = (gltf.meshes || []).flatMap((mesh) => mesh.primitives);
  if (parts.some((part) => part.extensions || part.targets)) return null;

  const corners = (part: Primitive) =>
    gltf.accessors![part.indices ?? part.attributes.POSITION].count;
  const triangles = parts.reduce(
    (sum, part) => sum + ((part.mode ?? 4) === 4 ? corners(part) / 3 : 0),
    0,
  );
  const share = Math.min(1, most / Math.max(triangles, 1));

  // The new buffer: replaced parts first, everything else that is still used after them.
  const chunks: Uint8Array[] = [];
  const views: BufferView[] = [];
  let length = 0;
  const add = (data: Uint8Array, target?: number, byteStride?: number) => {
    const padding = (4 - (length % 4)) % 4;
    if (padding) chunks.push(new Uint8Array(padding));
    length += padding;
    views.push({
      buffer: 0,
      byteOffset: length,
      byteLength: data.byteLength,
      ...(target ? { target } : {}),
      ...(byteStride ? { byteStride } : {}),
    });
    chunks.push(data);
    length += data.byteLength;
    return views.length - 1;
  };
  const accessors = (gltf.accessors || []).map((accessor) => ({ ...accessor }));
  const done = new Set<number>();
  const put = (accessor: Accessor, data: Uint8Array, target: number) => {
    const size = WIDTH[accessor.type] * BYTES[accessor.componentType];
    // Corner data starts and steps in fours, as glTF asks.
    accessors.push({
      ...accessor,
      byteOffset: 0,
      bufferView: add(data, target, size % 4 ? size : undefined),
    });
    done.add(accessors.length - 1);
    return accessors.length - 1;
  };

  // The pictures get smaller while the surface does: one after another, because an 8K
  // picture takes 256 MB while it is open.
  const images = gltf.images || [];
  const kinds = pictureKinds(gltf);
  const alpha = (gltf.materials || []).some((m) => m.alphaMode && m.alphaMode !== "OPAQUE");
  const oldViews = gltf.bufferViews || [];
  const picture = (i: number) => {
    const view = oldViews[images[i].bufferView!];
    const from = view.byteOffset || 0;
    return binary.subarray(from, from + view.byteLength);
  };
  const shares = [0, images.length ? 0 : 1];
  const tell = (which: 0 | 1, now: number) => {
    shares[which] = now;
    onProgress((shares[0] + shares[1]) / 2);
  };
  const pictures = (async () => {
    const result: Array<Awaited<ReturnType<Shrink>>> = [];
    for (let i = 0; i < images.length; i++) {
      const kind = kinds.get(i) ?? "other";
      const type = images[i].mimeType || "image/png";
      result.push(await shrink(picture(i), type, LIGHT_PIXELS[kind], alpha && kind === "colour"));
      tell(1, (i + 1) / images.length);
    }
    return result;
  })();
  pictures.catch(() => {}); // Heard below; the surface may fail first.

  let made = 0;
  for (const part of parts) {
    delete part.attributes.TANGENT; // The viewer finds it from the picture's direction.
    if (share >= 1 || (part.mode ?? 4) !== 4 || part.indices === undefined) continue;
    const own = gltf.accessors!;
    const at = own[part.attributes.POSITION];
    const raw = packed(gltf, binary, part.indices);
    const place = packed(gltf, binary, part.attributes.POSITION);
    if (!raw || !place || at.componentType !== FLOAT) return null;
    const kind = own[part.indices].componentType;
    const indices =
      kind === 5125
        ? new Uint32Array(raw.buffer)
        : Uint32Array.from(kind === 5123 ? new Uint16Array(raw.buffer) : raw);
    // Where the picture lies and which way the surface looks count as shape too.
    const guides: Array<{ data: Float32Array; width: number; weight: number }> = [];
    for (const [name, weight] of [
      ["NORMAL", 0.25],
      ["TEXCOORD_0", 0.5],
    ] as const) {
      const index = part.attributes[name];
      if (index === undefined || own[index].componentType !== FLOAT) continue;
      const data = packed(gltf, binary, index);
      if (data) guides.push({ data: floats(data), width: WIDTH[own[index].type], weight });
    }
    const width = guides.reduce((sum, guide) => sum + guide.width, 0);
    const attributes = new Float32Array(at.count * width);
    let column = 0;
    for (const guide of guides) {
      for (let i = 0; i < at.count; i++)
        for (let c = 0; c < guide.width; c++)
          attributes[i * width + column + c] = guide.data[i * guide.width + c];
      column += guide.width;
    }
    const target = Math.max(12, Math.floor((indices.length * share) / 3) * 3);
    const kept = await simplify({
      indices,
      places: floats(place),
      attributes,
      weights: guides.flatMap((guide) => Array<number>(guide.width).fill(guide.weight)),
      target,
    });
    const [order, count] = compact(kept);
    for (const [name, index] of Object.entries(part.attributes)) {
      const accessor = own[index];
      const data = packed(gltf, binary, index);
      if (!data) return null;
      const size = WIDTH[accessor.type] * BYTES[accessor.componentType];
      const chosen = new Uint8Array(count * size);
      for (let i = 0; i < order.length; i++)
        if (order[i] !== 0xffffffff)
          chosen.set(data.subarray(i * size, (i + 1) * size), order[i] * size);
      const next = { ...accessor, count };
      if (name === "POSITION") Object.assign(next, bounds(floats(chosen)));
      else {
        delete next.min;
        delete next.max;
      }
      part.attributes[name] = put(next, chosen, 34962);
    }
    part.indices = put(
      { componentType: 5125, count: kept.length, type: "SCALAR" },
      new Uint8Array(kept.buffer, kept.byteOffset, kept.byteLength),
      34963,
    );
    made += kept.length / 3;
    tell(0, Math.min(1, made / Math.max(1, triangles * share)));
  }

  const smaller = await pictures;
  images.forEach((image, i) => {
    image.bufferView = add(smaller[i]?.data ?? picture(i));
    if (smaller[i]) image.mimeType = smaller[i]!.mimeType;
  });
  if (images.every((image) => image.mimeType !== "image/webp")) {
    for (const texture of gltf.textures || []) {
      const webp = texture.extensions?.EXT_texture_webp;
      if (!webp) continue;
      texture.source ??= webp.source;
      delete texture.extensions!.EXT_texture_webp;
    }
    for (const list of [gltf.extensionsUsed, gltf.extensionsRequired]) {
      const place = list?.indexOf("EXT_texture_webp") ?? -1;
      if (place >= 0) list!.splice(place, 1);
    }
  }

  // Accessors that still point into the old file (skeletons, animations, small parts).
  const used = new Set(parts.flatMap((part) => [part.indices, ...Object.values(part.attributes)]));
  const elsewhere = JSON.stringify([gltf.skins, gltf.animations]);
  accessors.forEach((accessor, index) => {
    if (done.has(index) || accessor.bufferView === undefined) return;
    if (!used.has(index) && !elsewhere.includes(`:${index}`)) {
      delete accessor.bufferView; // Nothing reads it any more.
      accessor.count = 1;
      return;
    }
    const data = packed({ ...gltf, accessors: gltf.accessors }, binary, index);
    if (!data) throw new Error("unreadable accessor");
    accessor.byteOffset = 0;
    accessor.bufferView = add(data);
  });
  gltf.accessors = accessors;
  gltf.bufferViews = views;
  gltf.buffers = [{ byteLength: length }];
  gltf.asset = { version: "2.0", generator: "RuinedFooocus light copy" };
  const whole = new Uint8Array(length);
  let place = 0;
  for (const chunk of chunks) {
    whole.set(chunk, place);
    place += chunk.byteLength;
  }
  return writeGlb(gltf, whole);
}

function bounds(place: Float32Array) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < place.length; i++) {
    const axis = i % 3;
    if (place[i] < min[axis]) min[axis] = place[i];
    if (place[i] > max[axis]) max[axis] = place[i];
  }
  return { min, max };
}

/**
 * The surface in level slices of as many triangles each, to simplify them side by side.
 * Each has only its own corners; ``corners`` says which ones they are in the whole.
 */
export function slices(
  surface: Surface,
  count: number,
  compact: Compact,
): Array<Surface & { corners: Uint32Array }> {
  const { indices, places, attributes, weights } = surface;
  const triangles = indices.length / 3;
  let low = Infinity;
  let high = -Infinity;
  for (let i = 1; i < places.length; i += 3) {
    if (places[i] < low) low = places[i];
    if (places[i] > high) high = places[i];
  }
  // Heights in 4096 steps, then cut where each slice has its share of the triangles.
  const scale = 4096 / (high - low || 1);
  const step = (triangle: number) =>
    Math.min(4095, Math.floor((places[indices[triangle * 3] * 3 + 1] - low) * scale));
  const heights = new Uint32Array(4096);
  for (let i = 0; i < triangles; i++) heights[step(i)]++;
  const slice = new Uint8Array(4096);
  let below = 0;
  for (let i = 0; i < 4096; i++) {
    slice[i] = Math.min(count - 1, Math.floor((below * count) / triangles));
    below += heights[i];
  }
  const sizes = new Uint32Array(count);
  for (let i = 0; i < triangles; i++) sizes[slice[step(i)]]++;
  const parts = Array.from(sizes, (size) => new Uint32Array(size * 3));
  const filled = new Uint32Array(count);
  for (let i = 0; i < triangles; i++) {
    const part = slice[step(i)];
    parts[part].set(indices.subarray(i * 3, i * 3 + 3), filled[part]);
    filled[part] += 3;
  }
  const width = weights.length;
  return parts
    .filter((part) => part.length)
    .map((part) => {
      const [order, used] = compact(part); // ``part`` now counts its own corners.
      const corners = new Uint32Array(used);
      const own = {
        places: new Float32Array(used * 3),
        attributes: new Float32Array(used * width),
      };
      for (let i = 0; i < order.length; i++) {
        const at = order[i];
        if (at === 0xffffffff) continue;
        corners[at] = i;
        for (let c = 0; c < 3; c++) own.places[at * 3 + c] = places[i * 3 + c];
        for (let c = 0; c < width; c++) own.attributes[at * width + c] = attributes[i * width + c];
      }
      const share = part.length / indices.length;
      const target = Math.max(3, Math.round((surface.target * share) / 3) * 3);
      return { ...own, indices: part, weights, target, corners };
    });
}

/** ``parts`` of simplified slices as one surface again. */
export function joined(parts: Array<{ kept: Uint32Array; corners: Uint32Array }>): Uint32Array {
  const whole = new Uint32Array(parts.reduce((sum, part) => sum + part.kept.length, 0));
  let at = 0;
  for (const { kept, corners } of parts) {
    for (let i = 0; i < kept.length; i++) whole[at + i] = corners[kept[i]];
    at += kept.length;
  }
  return whole;
}
