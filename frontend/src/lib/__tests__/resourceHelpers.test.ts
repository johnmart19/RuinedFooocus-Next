import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { ModelConfigPayload } from "../../api/types.ts";
import { closestSize, loraMatchesFamily, wildcardItemFromRaw } from "../resourceHelpers.ts";
import { routeRequestKey } from "../routePreview.ts";
import { createDefaultDraft } from "../workspaceCapabilities.ts";

describe("resourceHelpers", () => {
  it("gives a video the shape of its start picture", () => {
    const sizes = [
      "1280x704 (16:9 · ComfyUI preset)",
      "952x952 (1:1)",
      "712x1264 (9:16)",
      "Custom...",
    ];
    assert.equal(closestSize(1024, 1024, sizes)?.width, 952);
    assert.equal(closestSize(1080, 1920, sizes)?.height, 1264);
    assert.equal(closestSize(1920, 1080, sizes)?.aspectRatio, sizes[0]);
    assert.equal(closestSize(0, 0, sizes), null);
  });

  it("matches LoRA families across normalized variants and SDXL derivatives", () => {
    assert.equal(loraMatchesFamily("SDXL 1.0", "SDXL"), true);
    assert.equal(loraMatchesFamily("Pony", "SDXL"), true);
    assert.equal(loraMatchesFamily("Illustrious", "SDXL 1.0"), true);
    assert.equal(loraMatchesFamily("Anima", "Anima Base"), true);
    assert.equal(loraMatchesFamily("Flux2", "SDXL"), false);
    assert.equal(loraMatchesFamily(null, "SDXL"), false);
  });

  it("humanizes and groups wildcard filenames", () => {
    assert.deepEqual(wildcardItemFromRaw("wildcards/cp_character_full.txt"), {
      path: "wildcards/cp_character_full.txt",
      name: "cp_character_full",
      token: "__cp_character_full__",
      label: "Full character",
      group: "Character",
    });
    assert.deepEqual(wildcardItemFromRaw("cp_hair_colour"), {
      path: "cp_hair_colour",
      name: "cp_hair_colour",
      token: "__cp_hair_colour__",
      label: "Hair colour",
      group: "Character",
    });
    assert.deepEqual(wildcardItemFromRaw("lovecraft_species"), {
      path: "lovecraft_species",
      name: "lovecraft_species",
      token: "__lovecraft_species__",
      label: "Species",
      group: "Lovecraft",
    });
    assert.deepEqual(wildcardItemFromRaw("eyecolor"), {
      path: "eyecolor",
      name: "eyecolor",
      token: "__eyecolor__",
      label: "Eye color",
      group: "General",
    });
  });

  it("skips route lookup when a multi-way media model has no inputs yet", () => {
    const config = {
      checkpoint: "triposplat.safetensors",
      family: "TripoSplat",
      uses_cfg: true,
      family_flags: {},
      performance_choices: [],
      selected_performance: "",
      sampling: { rows: [] },
      resolutions: [],
      samplers: [],
      schedulers: [],
      templates: { modes: ["Image to 3D", "Multi View"], workflows: [], options: [] },
      media: {
        kind: "3d",
        template: "default",
        length: null,
        frame_rate: null,
        inputs: [],
        from_image: true,
        from_prompt: false,
        ways: [["image"]],
      },
    } as unknown as ModelConfigPayload;
    const draft = createDefaultDraft();
    draft.checkpoint = "triposplat.safetensors";
    assert.equal(routeRequestKey(draft, config, "3d", "comfyui"), "");

    draft.startImage = { path: "uploads/ref.png", url: "/media/ref.png" };
    assert.notEqual(routeRequestKey(draft, config, "3d", "comfyui"), "");
  });
});
