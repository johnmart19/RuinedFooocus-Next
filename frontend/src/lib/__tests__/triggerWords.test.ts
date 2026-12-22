import assert from "node:assert/strict";
import { test } from "node:test";
import { addTriggerWords, hasTriggerWords, removeTriggerWords } from "../triggerWords.ts";

test("trigger words go in front, and only the ones the prompt lacks", () => {
  assert.equal(addTriggerWords("", "hanfu"), "hanfu");
  assert.equal(addTriggerWords("1girl, solo", "hanfu"), "hanfu, 1girl, solo");
  assert.equal(
    addTriggerWords("f3mm3s0ul3, 1girl, solo", "f3mm3s0ul3, solo, horns"),
    "horns, f3mm3s0ul3, 1girl, solo",
  );
  assert.equal(
    addTriggerWords("a girl in Hanfu on a bridge", "hanfu"),
    "a girl in Hanfu on a bridge",
  );
});

test("a word inside another word does not count", () => {
  assert.equal(hasTriggerWords("solocup, 1girl", "solo"), false);
  assert.equal(hasTriggerWords("(solo:1.2), 1girl", "solo"), true);
  assert.equal(hasTriggerWords("1girl, @ypuddinneko", "@ypuddinneko"), true);
});

test("removing takes out the tags and leaves the rest of the prompt", () => {
  assert.equal(removeTriggerWords("hanfu, 1girl, solo", "hanfu"), "1girl, solo");
  assert.equal(
    removeTriggerWords("(hanfu:1.2), 1girl\n---\nhanfu, cat", "hanfu"),
    "1girl\n---\ncat",
  );
  assert.equal(removeTriggerWords("a girl in hanfu", "hanfu"), "a girl in hanfu");
  assert.equal(removeTriggerWords("1girl,  solo ", "hanfu"), "1girl,  solo ");
});

test("a name with brackets is escaped, found and removed again", () => {
  const prompt = addTriggerWords("1girl", "alf (silver palace), maid");
  assert.equal(prompt, "alf \\(silver palace\\), maid, 1girl");
  assert.equal(hasTriggerWords(prompt, "alf (silver palace)"), true);
  assert.equal(removeTriggerWords(prompt, "alf (silver palace), maid"), "1girl");
});
