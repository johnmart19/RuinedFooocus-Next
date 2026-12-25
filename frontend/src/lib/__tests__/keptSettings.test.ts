import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { ModelConfigPayload } from "../../api/types.ts";
import { framesFor, secondsOf } from "../clipLength.ts";
import { restoredExtras, savedExtras } from "../savedDefaults.ts";
import { createDefaultDraft, reconcileDraftOnModelChange } from "../workspaceCapabilities.ts";

const config = (checkpoint: string, family: string, keys: string[]) =>
  ({
    checkpoint,
    family,
    templates: {
      workflows: [],
      options: keys.map((key) => ({
        name: key,
        label: key,
        kind: "BOOLEAN",
        choices: [],
        targets: [{ template: "t2i", key }],
      })),
    },
  }) as unknown as ModelConfigPayload;

describe("another model", () => {
  const first = reconcileDraftOnModelChange(
    { ...createDefaultDraft(), checkpoint: "a" },
    config("a", "SDXL", ["turbo", "old"]),
  ).draft;
  const set = { ...first, templateValues: { t2i: { turbo: false, old: true } }, checkpoint: "b" };

  it("of the same family keeps the options it has too", () => {
    const { draft } = reconcileDraftOnModelChange(set, config("b", "Pony", ["turbo"]));
    assert.deepEqual(draft.templateValues, { t2i: { turbo: false } });
  });

  it("of another family starts with its own", () => {
    const { draft } = reconcileDraftOnModelChange(set, config("b", "Anima", ["turbo"]));
    assert.deepEqual(draft.templateValues, {});
  });
});

describe("a clip's length", () => {
  const wan = { default: 121, min: 1, max: 161, step: 4 };
  it("in seconds becomes frames the model takes", () => {
    assert.equal(framesFor(5, 24, wan), 121);
    assert.equal(framesFor(2, 24, wan), 49);
    assert.equal(framesFor(60, 24, wan), 161);
    assert.equal(framesFor(0, 24, wan), 1);
    assert.equal(framesFor(60, 24, { ...wan, max: 160 }), 157);
    assert.equal(secondsOf(121, 24), 5);
  });
});

describe("saved defaults", () => {
  it("bring back every LoRA with its place, and Hires Fix, but no prompt text", () => {
    const draft = createDefaultDraft();
    draft.selectedLoras = Array.from({ length: 7 }, (_, i) => ({ name: `${i}`, strength: 0.5 }));
    draft.selectedLoras[6] = { name: "6", strength: 0.8, place: "left", prompt: "secret" };
    Object.assign(draft, { hiresEnabled: true, hiresScale: 2 });
    const saved = savedExtras(draft);
    assert.equal(JSON.stringify(saved).includes("secret"), false);
    const back = restoredExtras(saved, createDefaultDraft());
    assert.equal(back.selectedLoras?.length, 7);
    assert.deepEqual(back.selectedLoras?.[6], { name: "6", strength: 0.8, place: "left" });
    assert.deepEqual([back.hiresEnabled, back.hiresScale], [true, 2]);
  });

  it("ignore what is damaged or absent", () => {
    assert.deepEqual(restoredExtras({}, createDefaultDraft()), {});
    const odd = { lora_selection: [null, { name: 1 }], image_hires_choice: { hiresScale: "2" } };
    assert.deepEqual(restoredExtras(odd, createDefaultDraft()), { selectedLoras: [] });
  });
});
