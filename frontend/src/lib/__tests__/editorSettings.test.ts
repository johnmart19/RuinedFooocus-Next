import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  ADJUST,
  COLOR,
  COMPOSE,
  GRID,
  MASK,
  TRANSFORM,
  VISION,
  WEVISONE,
  adjustOptions,
  colorOptions,
  composeOptions,
  maskOptions,
  segmentOptions,
  toolProblem,
  transformOptions,
  transformSize,
} from "../editorSettings.ts";

const picture = { path: "a.png", url: "/a.png" };
const margins = { top: 0, bottom: 0, left: 128, right: 0, feather: 16 };
const now: Parameters<typeof toolProblem>[1] = {
  mask: null,
  toolModel: "model",
  workflow: { missingImages: 0 },
  vision: VISION,
  points: [],
  boxes: [],
  wevisone: WEVISONE,
  margins,
  compose: COMPOSE,
  madeBackground: false,
  grid: GRID,
  transform: TRANSFORM,
  color: COLOR,
  maskSettings: MASK,
};

describe("what an Editor tool sends", () => {
  it("keeps the picture's own size until one is typed", () => {
    const frame = { width: 1200, height: 800 };
    assert.deepEqual(transformSize(TRANSFORM, frame), { width: 1200, height: 800 });
    const crop = { ...TRANSFORM, operation: "crop", x: 200, height: 300 };
    assert.deepEqual(transformSize(crop, frame), { width: 1000, height: 300 });
    const sent = transformOptions(crop, frame, margins);
    assert.equal(sent.transform_width, 1000);
    assert.equal(sent.transform_left, 128);
  });

  it("sends only the prompts of the chosen way to point", () => {
    const points = [
      { x: 1, y: 2, positive: true },
      { x: 3, y: 4, positive: false },
    ];
    const clicked = segmentOptions(VISION, points, []);
    assert.equal(clicked.segment_positive_points, '[{"x":1,"y":2}]');
    assert.equal(clicked.segment_negative_points, '[{"x":3,"y":4}]');
    assert.ok(!("segment_max_instances" in clicked));
    const named = segmentOptions(
      { ...VISION, segmentBy: "text", segmentText: " dog " },
      points,
      [],
    );
    assert.equal(named.segment_positive_points, "[]");
    assert.equal(named.segment_text, "dog");
  });

  it("leaves out what is not set, and swaps a mask once", () => {
    assert.ok(!("color_reference" in colorOptions(COLOR)));
    assert.ok(!("composition_mask" in composeOptions(COMPOSE, "mask")));
    assert.equal(composeOptions({ ...COMPOSE, masked: true }, "mask").composition_mask, "mask");
    assert.equal(maskOptions({ ...MASK, invert: true }).mask_invert, true);
    assert.equal(maskOptions({ ...MASK, invert: true, operation: "invert" }).mask_invert, false);
    assert.equal(adjustOptions(ADJUST).shader_effect, "vibrance");
  });
});

describe("what an Editor tool still needs", () => {
  it("says it before the run", () => {
    assert.match(toolProblem("inpaint", now)!, /^Paint over/);
    assert.match(toolProblem("segment", now)!, /^Click on the image/);
    assert.match(toolProblem("compose", now)!, /background/);
    assert.match(toolProblem("image-grid", now)!, /one more picture/);
    assert.match(toolProblem("image-mask", now)!, /^Paint the mask/);
    assert.match(toolProblem("template", { ...now, workflow: null })!, /workflow/);
    assert.match(toolProblem("detect", { ...now, toolModel: "" })!, /model first/);
    assert.match(toolProblem("outpaint", { ...now, margins: { ...margins, left: 0 } })!, /margin/);
    assert.match(
      toolProblem("image-color", { ...now, color: { ...COLOR, operation: "blend" } })!,
      /second picture/,
    );
  });

  it("is quiet once a tool can run", () => {
    for (const action of ["edit", "upscale", "outpaint", "image-transform", "detect", "template"])
      assert.equal(toolProblem(action, now), null, action);
    assert.equal(toolProblem("inpaint", { ...now, mask: "mask" }), null);
    assert.equal(toolProblem("compose", { ...now, madeBackground: true }), null);
    assert.equal(toolProblem("image-grid", { ...now, grid: { ...GRID, images: [picture] } }), null);
    assert.equal(
      toolProblem("image-mask", { ...now, maskSettings: { ...MASK, operation: "color" } }),
      null,
    );
  });
});
