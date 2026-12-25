import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { ModelConfigPayload } from "../../api/types.ts";
import { activeGuide, pickGuide } from "../controlGuides.ts";
import { replayPatch } from "../replayPatch.ts";
import { buildGenerationPayload } from "../requestBuilder.ts";
import {
  createDefaultDraft,
  deriveCapabilities,
  validateGeneration,
  type WorkspaceDraft,
} from "../workspaceCapabilities.ts";

const CKPT = "model.safetensors";
const TYPES = {
  "Canny (high)": "canny",
  "Depth (high)": "depth",
  "ControlNet / T2I adapter": "control",
};
const config = (extra: Partial<ModelConfigPayload>) =>
  ({
    checkpoint: CKPT,
    uses_cfg: true,
    performance_choices: [],
    sampling: { rows: [] },
    templates: { picked: "", modes: [], mode_labels: [], summary: "", workflows: [], options: [] },
    resolutions: [],
    controlnet_preset_types: TYPES,
    ...extra,
  }) as unknown as ModelConfigPayload;
const sdxl = config({
  is_sdxl: true,
  control_guides: { canny: "file", depth: "file", recolour: "file", control: "file" },
  control_recipes: ["ordinary", "union"],
  controlnet_models: ["pose.safetensors"],
});
const anima = config({ is_sdxl: false, control_guides: { canny: "own", depth: "own" } });
const qwen = config({
  is_sdxl: false,
  control_guides: { canny: "own", alimama: "file" },
  control_recipes: ["ordinary", "alimama-inpaint"],
  controlnet_models: ["alimama.safetensors"],
});
const draftOf = (patch: Partial<WorkspaceDraft>): WorkspaceDraft => ({
  ...createDefaultDraft(),
  checkpoint: CKPT,
  ...patch,
});
const job = (draft: WorkspaceDraft, cfg: ModelConfigPayload) =>
  buildGenerationPayload(draft, deriveCapabilities(cfg, "images", "comfyui", CKPT), cfg);
const issues = (draft: WorkspaceDraft, cfg: ModelConfigPayload) =>
  validateGeneration(draft, deriveCapabilities(cfg, "images", "comfyui", CKPT), cfg).map(
    (issue) => issue.message,
  );

describe("ControlNet guides", () => {
  const picture = { img2imgPath: "in.png" };

  it("are sent only with a picture and only to a model that has them", () => {
    const canny = pickGuide("canny", createDefaultDraft());
    assert.equal(job(draftOf({ ...picture, ...canny }), sdxl).cn_selection, "Canny (high)");
    assert.equal(job(draftOf(canny), sdxl).cn_selection, undefined);
    const none = config({ is_sdxl: false });
    const sent = job(draftOf({ ...picture, ...canny, cnModel: "pose.safetensors" }), none);
    assert.equal(sent.cn_selection, undefined);
    assert.equal(sent.cn_model, undefined);
    assert.equal(sent.img2img_strength, 0.5);
  });

  it("name a Union ControlNet's guide themselves", () => {
    const chosen = { ...pickGuide("canny", createDefaultDraft()), controlRecipe: "union" };
    const sent = job(draftOf({ ...picture, ...chosen, cnModel: "pose.safetensors" }), sdxl);
    const { control_union_type: type } = sent.controlnet as Record<string, unknown>;
    assert.equal(type, "canny/lineart/anime_lineart/mlsd");
  });

  it("ask for a ControlNet only where RF has none of its own choice", () => {
    const pose = pickGuide("control", createDefaultDraft());
    assert.equal(activeGuide(draftOf({ ...picture, ...pose }), sdxl)?.needsModel, true);
    assert.equal(issues(draftOf({ ...picture, ...pose }), sdxl).length, 1);
    assert.deepEqual(
      issues(draftOf({ ...picture, ...pose, cnModel: "pose.safetensors" }), sdxl),
      [],
    );
    const canny = draftOf({ ...picture, ...pickGuide("canny", createDefaultDraft()) });
    assert.deepEqual(issues(canny, sdxl), []);
    assert.deepEqual(issues(canny, anima), []);
    assert.equal(activeGuide(canny, anima)?.own, true);
  });

  it("let AliMama change its own picture, and leave its recipe with another guide", () => {
    const chosen = pickGuide("alimama", createDefaultDraft());
    const draft = draftOf({ ...picture, ...chosen, cnModel: "alimama.safetensors" });
    draft.controlOpts = { ...draft.controlOpts, inpaint_image: { path: "own.png", url: "" } };
    const sent = job(draft, qwen);
    assert.equal(sent.control_recipe, "alimama-inpaint");
    assert.equal(sent.img2img_image, undefined);
    assert.equal((sent.controlnet as Record<string, unknown>).control_inpaint_image, "own.png");
    assert.equal(pickGuide("canny", chosen).controlRecipe, "ordinary");
  });
});

describe("settings that change nothing for a model", () => {
  it("PAG and FreeU go to SDXL only", () => {
    const draft = draftOf({ freeuV2: true, pagScale: "3" });
    const guidance = (cfg: ModelConfigPayload) =>
      job(draft, cfg).guidance as Record<string, unknown>;
    assert.deepEqual([guidance(sdxl).freeu_v2, guidance(sdxl).pag_scale], [true, 3]);
    assert.deepEqual([guidance(anima).freeu_v2, guidance(anima).pag_scale], [false, undefined]);
  });
});

describe("a picture sent to Generate", () => {
  it("is used at the picture's own strength, not ControlNet's full one", () => {
    const draft = draftOf({});
    const sent = { ...draft, ...replayPatch({ img2img_path: "edit.png" }, "", draft) };
    const payload = job(sent, sdxl);
    assert.equal(payload.img2img_strength, 0.5);
    assert.equal(payload.cn_strength, undefined);
  });
});

describe("files kept from another model", () => {
  it("do not stop one that takes none", () => {
    const video = config({
      is_sdxl: false,
      media: {
        kind: "video",
        from_image: false,
        from_prompt: true,
        ways: [[]],
        inputs: ["positive"],
      },
    } as unknown as Partial<ModelConfigPayload>);
    const draft = draftOf({ startImage: { path: "start.png", url: "" } });
    const caps = deriveCapabilities(video, "video", "comfyui", CKPT);
    assert.deepEqual(validateGeneration(draft, caps, video), []);
    assert.equal(buildGenerationPayload(draft, caps, video).media_image, undefined);
  });
});
