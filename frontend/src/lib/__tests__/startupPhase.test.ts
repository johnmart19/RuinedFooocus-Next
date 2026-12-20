import { test } from "node:test";
import assert from "node:assert/strict";

import { startupPhase } from "../startupPhase.ts";

test("names what the first start is doing from the newest log line", () => {
  assert.match(
    startupPhase(["Torch platform: Windows: rocm10.2", "Cloning ComfyUI (up to 300 seconds)..."]),
    /ComfyUI and its add-ons/,
  );
  assert.match(
    startupPhase(["Collecting spandrel (from -r requirements.txt (line 31))"]),
    /Python packages/,
  );
  assert.match(startupPhase(["Downloading torch-2.15.0+rocm10.2-cp312-win_amd64.whl"]), /PyTorch/);
  assert.match(startupPhase(["Collecting kornia", "Starting backend server..."]), /workspace/);
  assert.match(startupPhase([]), /Initializing ComfyUI/);
});
