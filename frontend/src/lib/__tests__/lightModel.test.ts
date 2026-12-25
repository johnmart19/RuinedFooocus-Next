import { test } from "node:test";
import assert from "node:assert/strict";
import { MeshoptSimplifier } from "meshoptimizer/simplifier";

import { joined, lighten, readGlb, slices, writeGlb, type Simplify } from "../lightModel.ts";

const compact = MeshoptSimplifier.compactMesh;
const simplify: Simplify = async (surface) =>
  MeshoptSimplifier.simplifyWithAttributes(
    surface.indices,
    surface.places,
    3,
    surface.attributes,
    surface.weights.length,
    surface.weights,
    null,
    surface.target,
    1,
  )[0];

/** A wavy sheet of ``side`` x ``side`` squares with one PNG, as RF's files are laid out. */
function sheet(side: number): ArrayBuffer {
  const row = side + 1;
  const place = new Float32Array(row * row * 3);
  const uv = new Float32Array(row * row * 2);
  const corners: number[] = [];
  for (let y = 0; y < row; y++)
    for (let x = 0; x < row; x++) {
      const at = y * row + x;
      place.set([x / side, y / side, Math.sin(x / 9) / 20], at * 3);
      uv.set([x / side, y / side], at * 2);
      if (x < side && y < side) corners.push(at, at + 1, at + row, at + 1, at + row + 1, at + row);
    }
  const indices = new Uint32Array(corners);
  const picture = new Uint8Array([1, 2, 3, 4]);
  const parts = [place, uv, indices, picture].map(
    (part) => new Uint8Array(part.buffer, part.byteOffset, part.byteLength),
  );
  const views = parts.map((part, i) => ({
    buffer: 0,
    byteOffset: parts.slice(0, i).reduce((sum, p) => sum + p.length, 0),
    byteLength: part.length,
  }));
  const binary = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  parts.forEach((part, i) => binary.set(part, views[i].byteOffset));
  return writeGlb(
    {
      asset: { version: "2.0", extras: { prompt: "a graph" } },
      buffers: [{ byteLength: binary.length }],
      bufferViews: views,
      accessors: [
        { bufferView: 0, componentType: 5126, count: row * row, type: "VEC3" },
        { bufferView: 1, componentType: 5126, count: row * row, type: "VEC2" },
        { bufferView: 2, componentType: 5125, count: indices.length, type: "SCALAR" },
      ],
      images: [{ bufferView: 3, mimeType: "image/png" }],
      textures: [{ source: 0 }],
      materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
      meshes: [
        { primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, indices: 2, material: 0 }] },
      ],
      nodes: [{ mesh: 0 }],
      scenes: [{ nodes: [0] }],
    } as never,
    binary,
  );
}

test("a light copy has fewer triangles and smaller pictures, on the same places", async () => {
  await MeshoptSimplifier.ready;
  const asked: unknown[] = [];
  const light = await lighten(
    sheet(60),
    simplify,
    compact,
    async (_data, type, largest, alpha) => {
      asked.push([type, largest, alpha]);
      return { data: new Uint8Array([9, 9]), mimeType: "image/jpeg" };
    },
    () => {},
    1000,
  );
  const { gltf, binary } = readGlb(light!)!;
  const part = gltf.meshes![0].primitives[0];
  const triangles = gltf.accessors![part.indices!].count / 3;
  assert.ok(triangles > 100 && triangles <= 1000, String(triangles));
  assert.deepEqual(asked, [["image/png", 4096, false]]);
  assert.equal(gltf.images![0].mimeType, "image/jpeg");
  const place = gltf.accessors![part.attributes.POSITION];
  assert.deepEqual([place.min![0], place.max![0]], [0, 1]);
  // Every corner still has its own spot of the picture.
  const read = (index: number, width: number) => {
    const view = gltf.bufferViews![gltf.accessors![index].bufferView!];
    const from = binary.byteOffset + view.byteOffset!;
    return new Float32Array(binary.buffer.slice(from, from + place.count * width * 4));
  };
  const [places, uvs] = [read(part.attributes.POSITION, 3), read(part.attributes.TEXCOORD_0, 2)];
  for (let i = 0; i < place.count; i++) {
    assert.equal(places[i * 3], uvs[i * 2]);
    assert.equal(places[i * 3 + 1], uvs[i * 2 + 1]);
  }
});

test("a WebP color picture that is the file's first one keeps a color picture's size", async () => {
  const { gltf, binary } = readGlb(sheet(4))!;
  gltf.textures = [{ extensions: { EXT_texture_webp: { source: 0 } } }];
  gltf.images![0].mimeType = "image/webp";
  const asked: number[] = [];
  await lighten(writeGlb(gltf, binary), simplify, compact, async (_data, _type, largest) => {
    asked.push(largest);
    return null;
  });
  assert.deepEqual(asked, [4096]);
});

test("slices hold every triangle once and join to the same surface", async () => {
  await MeshoptSimplifier.ready;
  const { gltf, binary } = readGlb(sheet(20))!;
  const views = gltf.bufferViews!;
  const cut = (i: number) => {
    const from = binary.byteOffset + views[i].byteOffset!;
    return binary.buffer.slice(from, from + views[i].byteLength) as ArrayBuffer;
  };
  const indices = new Uint32Array(cut(2));
  const surface = {
    indices,
    places: new Float32Array(cut(0)),
    attributes: new Float32Array(cut(1)),
    weights: [1, 1],
    target: indices.length,
  };
  const parts = slices(surface, 3, compact);
  assert.equal(parts.length, 3);
  for (const part of parts)
    part.corners.forEach((corner, own) =>
      assert.equal(part.places[own * 3 + 1], surface.places[corner * 3 + 1]),
    );
  const whole = joined(parts.map((part) => ({ kept: part.indices, corners: part.corners })));
  const triangles = (list: Uint32Array) =>
    Array.from({ length: list.length / 3 }, (_, i) => {
      const [a, b, c] = list.slice(i * 3, i * 3 + 3);
      return a < b && a < c ? `${a},${b},${c}` : b < c ? `${b},${c},${a}` : `${c},${a},${b}`;
    }).sort();
  assert.deepEqual(triangles(whole), triangles(indices));
});

test("files it cannot read safely are left alone", async () => {
  const none = async () => null;
  assert.equal(await lighten(new ArrayBuffer(40), simplify, compact, none), null);
  const read = readGlb(sheet(4))!;
  read.gltf.extensionsRequired = ["KHR_draco_mesh_compression"];
  assert.equal(await lighten(writeGlb(read.gltf, read.binary), simplify, compact, none), null);
});
