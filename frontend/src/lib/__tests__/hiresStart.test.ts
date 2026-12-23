import { test } from "node:test";
import assert from "node:assert/strict";
import { hiresStart, withHiresUpscaler } from "../hiresStart.ts";

const fresh = { hiresUpscaler: "Latent", hiresDenoise: 0.55 };
const both = ["Latent", "2× General (RealESRGAN)"];

test("Hires fix starts with an installed upscaler and little redrawing", () => {
  assert.deepEqual(hiresStart(fresh, both, {}), { hiresUpscaler: both[1], hiresDenoise: 0.3 });
  // One that still has to be downloaded isn't chosen by itself.
  assert.deepEqual(hiresStart(fresh, both, { [both[1]]: { bytes: 1 } }), fresh);
});

test("values set by hand stay", () => {
  const own = { hiresUpscaler: "Latent", hiresDenoise: 0.7 };
  assert.deepEqual(hiresStart(own, both, {}), own);
  assert.equal(withHiresUpscaler(own, both[1]).hiresDenoise, 0.7);
  assert.equal(withHiresUpscaler(fresh, both[1]).hiresDenoise, 0.3);
});
