import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { ModelConfigPayload } from "../../api/types.ts";
import { buildGenerationPayload } from "../requestBuilder.ts";
import { replayPatch } from "../replayPatch.ts";
import {
  createDefaultDraft,
  deriveCapabilities,
  validateGeneration,
  type WorkspaceDraft,
} from "../workspaceCapabilities.ts";

const CKPT = "anima-base-v1.0.safetensors";
const config = {
  checkpoint: CKPT,
  family: "Anima",
  uses_cfg: true,
  family_flags: {},
  performance_choices: [],
  selected_performance: "",
  sampling: { rows: [] },
  templates: { picked: "", modes: [], mode_labels: [], summary: "", workflows: [], options: [] },
  resolutions: [],
  samplers: [],
  schedulers: [],
} as unknown as ModelConfigPayload;

const reuse = (draft: WorkspaceDraft, setup: Record<string, unknown>) => ({
  ...draft,
  ...replayPatch({ ...setup, from_result: true }, CKPT, draft),
});
const job = (draft: WorkspaceDraft) =>
  buildGenerationPayload(draft, deriveCapabilities(config, "images", "comfyui", CKPT), config);

const withLora = {
  base_model_name: CKPT,
  prompt: "lora and source",
  loras: [[0, "0.75 - style.safetensors"]],
  img2img_path: "D:/outputs/source.png",
  img2img_url: "/media/source.png",
  seed: 11,
};
const plain = { base_model_name: CKPT, prompt: "plain", loras: [], seed: 0 };

describe("reusing a saved result replaces the job, not the user's preferences", () => {
  it("brings the result's own text encoder and VAE, and the automatic ones too", () => {
    const parts = { vae_qwen_image: "sharp.safetensors", clip_qwen3_06b: null };
    let draft = reuse(createDefaultDraft(), { ...plain, image_component_overrides: parts });
    assert.deepEqual(job(draft).image_component_overrides, parts);
    draft = reuse(draft, plain);
    assert.equal(job(draft).image_component_overrides, undefined);
  });

  it("a plain result after one with a LoRA and a source sends neither", () => {
    let draft: WorkspaceDraft = { ...createDefaultDraft(), checkpoint: CKPT, imageNumber: 3 };
    draft = reuse(draft, withLora);
    const first = job(draft);
    assert.deepEqual(first.loras, [{ name: "style.safetensors", strength: 0.75 }]);
    assert.equal(first.img2img_image, "D:/outputs/source.png");

    draft = reuse(draft, plain);
    const second = job(draft);
    assert.equal(second.prompt, "plain");
    assert.deepEqual(second.loras, []);
    assert.equal(second.img2img_image, undefined);
    assert.equal(second.cn_selection, undefined);
    assert.deepEqual(second.reference_images, []);
    assert.equal(second.seed, 0); // an explicit zero is a value
    assert.equal(second.image_number, 3); // a preference survives
  });

  it("older metadata without the newer fields still clears the earlier job", () => {
    let draft = reuse({ ...createDefaultDraft(), checkpoint: CKPT }, withLora);
    draft = reuse(draft, { base_model_name: CKPT, prompt: "old file" });
    assert.deepEqual(draft.selectedLoras, []);
    assert.equal(draft.img2imgPath, "");
    assert.equal(draft.hiresEnabled, false);
  });

  it("reusing the same result twice gives the same job", () => {
    const once = reuse({ ...createDefaultDraft(), checkpoint: CKPT }, withLora);
    const twice = reuse(once, withLora);
    assert.deepEqual(job(twice), job(once));
  });

  it("explicit false is kept", () => {
    const draft = reuse(
      { ...createDefaultDraft(), checkpoint: CKPT, hiresEnabled: true },
      { ...plain, hires_enabled: false },
    );
    assert.equal(draft.hiresEnabled, false);
  });

  it("a partial handoff (Models, Chat) only sets what it names", () => {
    const draft: WorkspaceDraft = {
      ...createDefaultDraft(),
      checkpoint: CKPT,
      selectedLoras: [{ name: "style.safetensors", strength: 0.75 }],
      img2imgPath: "D:/outputs/source.png",
    };
    const chat = { ...draft, ...replayPatch({ prompt: "from chat" }, "", draft) };
    assert.equal(chat.prompt, "from chat");
    assert.deepEqual(chat.selectedLoras, draft.selectedLoras);
    assert.equal(chat.img2imgPath, "D:/outputs/source.png");
  });
});

describe("a video's end image", () => {
  const video = (end_image?: boolean) =>
    ({
      ...config,
      media: {
        kind: "video",
        template: "wan",
        length: null,
        frame_rate: null,
        from_image: true,
        from_prompt: true,
        ...(end_image === undefined ? {} : { end_image }),
      },
    }) as unknown as ModelConfigPayload;
  const send = (draft: WorkspaceDraft, model = video(true)) =>
    buildGenerationPayload(draft, deriveCapabilities(model, "video", "comfyui", CKPT), model);
  const start = { path: "D:/in/start.png", url: "/start" };
  const end = { path: "D:/in/end.png", url: "/end" };
  const both = { ...createDefaultDraft(), checkpoint: CKPT, startImage: start, endImage: end };

  it("is sent only with a start image, to a model that takes one", () => {
    assert.equal(send(both).media_end_image, end.path);
    assert.equal("media_end_image" in send({ ...both, endImage: null }), false);
    assert.equal("media_end_image" in send({ ...both, startImage: null }), false);
    for (const model of [video(false), video()])
      assert.equal("media_end_image" in send(both, model), false);
  });

  it("is asked for before Generate by a model that needs both", () => {
    const model = video(true);
    Object.assign(model.media as object, { needs_end_image: true });
    const caps = deriveCapabilities(model, "video", "comfyui", CKPT);
    const fields = (draft: WorkspaceDraft) =>
      validateGeneration(draft, caps, model).map((issue) => issue.field);
    assert.ok(fields({ ...both, endImage: null }).includes("endImage"));
    assert.ok(!fields(both).includes("endImage"));
  });

  it("comes back with Reuse setup, and leaves with a result that had none", () => {
    const setup = {
      base_model_name: CKPT,
      media_image: start.path,
      media_image_url: start.url,
      media_end_image: end.path,
      media_end_image_url: end.url,
    };
    const draft = reuse(createDefaultDraft(), setup);
    assert.deepEqual([draft.startImage, draft.endImage], [start, end]);
    const { media_end_image: _path, media_end_image_url: _url, ...without } = setup;
    assert.equal(reuse(draft, without).endImage, null);
    // Its start image is gone: the end image alone has no use.
    const { media_image: _start, media_image_url: _startUrl, ...endOnly } = setup;
    assert.equal(reuse(draft, endOnly).endImage, null);
    // A partial handoff (a prompt from Chat) leaves both alone.
    assert.equal("endImage" in replayPatch({ prompt: "x" }, "", draft), false);
  });
});
