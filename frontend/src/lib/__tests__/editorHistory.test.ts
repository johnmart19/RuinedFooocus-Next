import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { historyLine } from "../editorTools.ts";

// o -> a -> x, undone, then a -> b -> c: the result x is no longer on the line.
const steps = [
  ["a", "o"],
  ["x", "a"],
  ["b", "a"],
  ["c", "b"],
].map(([result_id, parent_id]) => ({ result_id, parent_id }));

function at(id: string, canRedo: boolean, made: typeof steps = steps): [string, number] {
  const line = historyLine({
    steps: made,
    current: { artifact_id: id },
    original: { artifact_id: "o" },
    original_url: "u",
    can_redo: canRedo,
  } as Parameters<typeof historyLine>[0]);
  return [line.steps.map((step) => step.id).join(""), line.current];
}

describe("the Editor's line of steps", () => {
  it("shows the steps to the current picture and those Redo brings back", () => {
    assert.deepEqual(at("c", false), ["oabc", 3]);
    assert.deepEqual(at("o", true), ["oabc", 0]);
    assert.deepEqual(at("a", true), ["oabc", 1]);
    assert.deepEqual(at("o", false, []), ["o", 0]);
  });

  it("leaves the original out when the first steps are no longer kept", () => {
    assert.deepEqual(at("c", false, steps.slice(2)), ["bc", 1]);
  });
});
