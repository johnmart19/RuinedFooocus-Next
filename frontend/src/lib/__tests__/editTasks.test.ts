import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  EDIT_TASKS,
  activeTask,
  betterPainted,
  spaceMargins,
  taskProblem,
  taskPrompt,
} from "../editTasks.ts";

const task = (id: string) => EDIT_TASKS.find((item) => item.id === id)!;

describe("the Editor's simple start", () => {
  it("is left as soon as another tool is chosen", () => {
    assert.equal(activeTask("part", "inpaint")?.id, "part");
    assert.equal(activeTask("part", "segment"), null);
    assert.equal(activeTask(null, "inpaint"), null);
  });

  it("asks for the painted place and the words before a run", () => {
    assert.match(taskProblem(task("part"), "a hat", null)!, /Paint over/);
    assert.match(taskProblem(task("remove"), " ", "mask")!, /what to remove/);
    assert.equal(taskProblem(task("part"), "a hat", "mask"), null);
    assert.equal(taskProblem(task("redraw"), "", null), null);
    assert.equal(taskProblem(null, "", null), null);
  });

  it("writes the request the user need not know", () => {
    assert.match(
      taskPrompt(task("remove"), "the lamp"),
      /^Remove the lamp completely, .* background/,
    );
    assert.match(taskPrompt(task("redraw"), ""), /^Restore/);
    assert.match(taskPrompt(task("redraw"), "Keep the hat."), /text\. Keep the hat\.$/);
    assert.equal(taskPrompt(null, "as typed"), "as typed");
    assert.match(taskPrompt(task("part"), "Use this phone.", true), /^Use this phone\. .*second/);
    assert.equal(taskPrompt(task("part"), "Use this phone.", false), "Use this phone.");
  });

  it("points to painting for a word, not for the light", () => {
    assert.equal(betterPainted(task("whole"), 'Change "CAMERA" to "PHOTOS"'), true);
    assert.equal(betterPainted(task("whole"), "Измени дату на 24 декабря"), true);
    assert.equal(betterPainted(task("whole"), "Make it evening"), false);
    assert.equal(betterPainted(task("part"), "Change the title"), false);
  });

  it("turns sides and an amount into margins", () => {
    assert.deepEqual(spaceMargins(["bottom"], "more", 1672, 941), {
      top: 0,
      bottom: 232,
      left: 0,
      right: 0,
      feather: 16,
    });
    assert.equal(spaceMargins(["left"], "lot", 4096, 4064).left, 1024);
    assert.equal(spaceMargins(["top"], "little", 300, 200).top, 64);
  });
});
