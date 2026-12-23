import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { ModelConfigPayload } from "../../api/types.ts";
import { buildGenerationPayload } from "../requestBuilder.ts";
import { createDefaultDraft, deriveCapabilities } from "../workspaceCapabilities.ts";

describe("Turbo mode on the Video page", () => {
  const config = {
    checkpoint: "wan.safetensors",
    speed: { lora: "turbo.safetensors", strength: 1, steps: 4, cfg: 1, download: null },
    sampling: { rows: [{ key: "custom_steps", value: 20 }] },
  } as unknown as ModelConfigPayload;
  const send = (turbo: boolean) => {
    const draft = { ...createDefaultDraft(), checkpoint: "wan.safetensors", turbo };
    draft.performancePreset = "Model Defaults";
    const caps = {
      ...deriveCapabilities(config, "video", "comfyui", "wan.safetensors"),
      mediaKind: "video",
      supportsSampling: true,
    } as ReturnType<typeof deriveCapabilities>;
    return buildGenerationPayload(draft, caps, config);
  };

  it("sends its own steps without a performance that would replace them", () => {
    const on = send(true);
    assert.equal(on.steps, 4);
    assert.equal(on.performance, undefined);
    assert.deepEqual(on.loras, [{ name: "turbo.safetensors", strength: 1 }]);
  });
  it("keeps the model's performance without Turbo", () => {
    const off = send(false);
    assert.equal(off.steps, 20);
    assert.equal(off.performance, "Model Defaults");
  });
});
