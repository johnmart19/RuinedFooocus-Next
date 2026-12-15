import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  addCurvePoint,
  boxFromCorners,
  clampBox,
  curveSamples,
  extentFor,
  moveBox,
  moveColor,
  moveCurvePoint,
  removeCurvePoint,
  resizeBox,
} from "../structuredValues.ts";

describe("box editing keeps image-pixel boxes inside their canvas", () => {
  const canvas = { width: 896, height: 1152 };
  it("moves, resizes and draws within the canvas", () => {
    const box = { x: 128, y: 192, width: 736, height: 896, metadata: { desc: "dress" } };
    assert.deepEqual(moveBox(box, 500, 0, canvas), { ...box, x: 160 });
    assert.equal(resizeBox(box, 400, 0, canvas).width, 768);
    assert.deepEqual(boxFromCorners({ x: 300.4, y: 20 }, { x: 100, y: 80.6 }, canvas), {
      x: 100,
      y: 20,
      width: 200,
      height: 61,
    });
    assert.deepEqual(clampBox({ x: -5, y: 0, width: 0, height: 3 }), {
      x: 0,
      y: 0,
      width: 1,
      height: 3,
    });
  });
  it("a crop region without a known source spans every box", () => {
    assert.deepEqual(extentFor(null, [{ x: 4728, y: 0, width: 1608, height: 2688 }]), {
      width: 6336,
      height: 2688,
    });
  });
});

describe("curve editing", () => {
  const curve = {
    points: [
      [0, 0],
      [1, 1],
    ] as Array<[number, number]>,
    interpolation: "monotone_cubic",
  };
  it("adds points in order and keeps the interpolation", () => {
    const added = addCurvePoint(curve, 0.5, 1.4);
    assert.deepEqual(added.points, [
      [0, 0],
      [0.5, 1],
      [1, 1],
    ]);
    assert.equal(added.interpolation, "monotone_cubic");
  });
  it("keeps the end points and each point between its neighbours", () => {
    const three = addCurvePoint(curve, 0.5, 0.5);
    assert.deepEqual(moveCurvePoint(three, 1, 1.5, 0.2).points[1], [1, 0.2]);
    assert.deepEqual(moveCurvePoint(three, 0, 0.3, 0.1).points[0], [0, 0.1]);
    assert.equal(removeCurvePoint(three, 0).points.length, 3);
    assert.equal(removeCurvePoint(three, 1).points.length, 2);
  });
});

describe("palette ordering", () => {
  it("moves a colour and ignores moves past the ends", () => {
    assert.deepEqual(moveColor(["#111111", "#222222"], 0, 1), ["#222222", "#111111"]);
    assert.deepEqual(moveColor(["#111111"], 0, 1), ["#111111"]);
  });
});

describe("curve drawing follows the node's interpolation", () => {
  it("a monotone cubic passes through every point and stays in range", () => {
    const curve = {
      points: [
        [0, 0],
        [0.5, 0.8],
        [0.7, 0.4],
        [1, 1],
      ] as Array<[number, number]>,
      interpolation: "monotone_cubic",
    };
    const drawn = curveSamples(curve, 100);
    for (const [x, y] of curve.points) {
      const near = drawn.find((p) => Math.abs(p[0] - x) < 1e-9);
      assert.ok(near && Math.abs(near[1] - y) < 1e-9, `${x}`);
    }
    assert.ok(drawn.every(([, y]) => y >= 0 && y <= 1));
  });
  it("linear draws the points themselves", () => {
    const curve = {
      points: [
        [0, 0],
        [0.5, 0.2],
        [1, 1],
      ] as Array<[number, number]>,
      interpolation: "linear",
    };
    assert.deepEqual(curveSamples(curve), curve.points);
  });
});
