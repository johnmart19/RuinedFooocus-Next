import { test } from "node:test";
import assert from "node:assert/strict";

import { fitDistance } from "../fitView.ts";

const HALF = Math.tan(Math.PI / 8); // The viewer's 45 degrees.
const FROM: [number, number, number] = [0.6, 0.4, 0.8];

/** How much of the picture's half the furthest corner reaches (1 = its edge). */
function reach(size: [number, number, number]) {
  const distance = fitDistance(size, FROM, HALF);
  const length = Math.hypot(...FROM);
  const d = FROM.map((v) => v / length);
  const flat = Math.hypot(d[0], d[2]);
  const right = [d[2] / flat, 0, -d[0] / flat];
  const up = [-d[1] * right[2], d[2] * right[0] - d[0] * right[2], d[1] * right[0]].map((v, i) =>
    i === 0 ? d[1] * right[2] : i === 1 ? v : -d[1] * right[0],
  );
  let most = 0;
  for (const x of [-0.5, 0.5])
    for (const y of [-0.5, 0.5])
      for (const z of [-0.5, 0.5]) {
        const c = [x * size[0], y * size[1], z * size[2]];
        const at = (axis: number[]) => c[0] * axis[0] + c[1] * axis[1] + c[2] * axis[2];
        const depth = (distance - at(d)) * HALF;
        most = Math.max(most, Math.abs(at(right)) / depth, Math.abs(at(up)) / depth);
      }
  return most;
}

test("every shape is wholly in view and fills most of it", () => {
  const shapes: Array<[number, number, number]> = [
    [1, 1, 1],
    [0.3, 1.8, 0.3],
    [4, 0.1, 4],
    [5, 1, 0.5],
    [0.5, 1, 5],
    [0.001, 0.002, 0.001],
    [900, 900, 900],
  ];
  for (const shape of shapes) {
    const most = reach(shape);
    assert.ok(most < 0.95 && most > 0.8, `${shape}: ${most}`);
  }
});
