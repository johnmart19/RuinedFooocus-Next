import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { ModelConfigPayload } from "../../api/types.ts";
import { queueWrite } from "../pendingWrites.ts";
import { settledDraft, type DraftSnapshot } from "../settledDraft.ts";
import { createDefaultDraft } from "../workspaceCapabilities.ts";

const W = "image_anima_lllite_depth_control_to_image";
const later = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const config = (picked: string, cfg: number) =>
  ({
    checkpoint: "anima.safetensors",
    templates: { picked, modes: [], mode_labels: [], summary: "", workflows: [], options: [] },
    performance_choices: [],
    selected_performance: "",
    sampling: { rows: [{ key: "cfg", value: cfg }] },
  }) as unknown as ModelConfigPayload;

describe("Generate reads the settings once they have landed", () => {
  it("waits for a sampling write still in flight", async () => {
    const draft = { ...createDefaultDraft(), checkpoint: "anima.safetensors" };
    let current = config("", 3.5);
    // The CFG edit's response arrives 60 ms after Generate was pressed.
    void queueWrite(async () => {
      await later(60);
      current = config("", 4.5);
    });
    const got = await settledDraft("images", { current: null }, () => ({
      draft,
      config: current,
      audioEngine: "comfyui",
    }));
    assert.equal(got?.config?.sampling.rows[0].value, 4.5);
  });

  it("waits for the config of a reused workflow instead of sending an older one", async () => {
    const draft = {
      ...createDefaultDraft(),
      checkpoint: "anima.safetensors",
      selectedWorkflow: W,
      templateValues: { [W]: { output: "sky_mask" } },
    };
    let current = config("", 3.5); // Automatic's, from before the reuse
    const load = {
      current: later(80).then(() => {
        current = config(W, 3.5);
      }),
    };
    const snapshot = (): DraftSnapshot => ({ draft, config: current, audioEngine: "comfyui" });
    const got = await settledDraft("images", load, snapshot);
    assert.equal(got?.config?.templates.picked, W);
    assert.deepEqual(got?.draft.templateValues, { [W]: { output: "sky_mask" } });
  });

  it("gives up rather than run with a config that never loads", async () => {
    const draft = { ...createDefaultDraft(), checkpoint: "anima.safetensors", selectedWorkflow: W };
    const got = await settledDraft(
      "images",
      { current: Promise.resolve() },
      () => ({ draft, config: config("", 3.5), audioEngine: "comfyui" }),
      { attempts: 3, tick: 1 },
    );
    assert.equal(got, null);
  });
});
