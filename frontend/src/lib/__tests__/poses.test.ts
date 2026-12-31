import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { describe, it } from "node:test";
import {
  chosenPose,
  chosenView,
  POSE_GROUPS,
  posePicture,
  posesFor,
  swapPose,
  VIEWS,
} from "../poses.ts";

const named = (label: string) =>
  [...POSE_GROUPS.flatMap((group) => group.poses), ...VIEWS].find((one) => one.label === label)!;

describe("poses in the prompt", () => {
  it("adds, replaces and takes out a pose, and leaves the user's words", () => {
    const hips = swapPose("a knight in the rain", null, named("Hands on hips"));
    assert.equal(hips, `a knight in the rain, ${named("Hands on hips").text}`);
    const jump = swapPose(`${hips}, oil painting`, chosenPose(hips), named("Jumping"));
    assert.equal(jump, `a knight in the rain, ${named("Jumping").text}, oil painting`);
    assert.equal(
      swapPose(jump, chosenPose(jump), named("Jumping")),
      "a knight in the rain, oil painting",
    );
  });

  it("starts an empty prompt and follows a full stop", () => {
    const text = named("Hug").text;
    assert.equal(swapPose("", null, named("Hug")), text);
    assert.equal(swapPose("Two friends. ", null, named("Hug")), `Two friends. ${text}`);
    assert.equal(swapPose(text, named("Hug"), named("Hug")), "");
  });

  it("keeps a view beside a pose that names one itself", () => {
    const back = swapPose("a man", null, named("Looking over the shoulder"));
    assert.equal(chosenView(back), null);
    const both = swapPose(back, null, named("From below"));
    assert.equal(chosenView(both)?.label, "From below");
    assert.equal(chosenPose(both)?.label, "Looking over the shoulder");
  });

  it("no pose is found inside another one's text", () => {
    for (const one of POSE_GROUPS.flatMap((group) => group.poses)) {
      assert.equal(chosenPose(`x, ${one.text}`), one);
      assert.equal(chosenView(`x, ${one.text}`), null, one.label);
    }
  });

  it("offers movement for clips and the T-pose for 3D and its pictures", () => {
    const titles = (page: string) => posesFor(page).map((group) => group.title);
    assert.ok(titles("video").includes("Movement") && !titles("video").includes("For a 3D figure"));
    assert.ok(titles("3d").includes("For a 3D figure") && !titles("3d").includes("Movement"));
    assert.ok(
      titles("images").includes("For a 3D figure") && !titles("images").includes("Movement"),
    );
  });

  it("every pose and view has its own picture", () => {
    const all = [...POSE_GROUPS.flatMap((group) => group.poses), ...VIEWS];
    assert.equal(new Set(all.map(posePicture)).size, all.length);
    for (const one of all) {
      const file = new URL(`../../../public${posePicture(one)}`, import.meta.url);
      assert.ok(existsSync(file), one.label);
    }
  });

  it("every name can be translated", () => {
    const file = "../../../../ruinedfooocus/resources/translations/legacy-keys.json";
    const known = new Set(
      Object.keys(JSON.parse(readFileSync(new URL(file, import.meta.url), "utf8"))),
    );
    for (const group of [...POSE_GROUPS, { title: "Camera view", poses: VIEWS }])
      for (const text of [group.title, ...group.poses.map((one) => one.label)])
        assert.ok(known.has(text), text);
  });
});
