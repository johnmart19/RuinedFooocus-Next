import assert from "node:assert/strict";
import { test } from "node:test";
import { familyLabel } from "../familyLabel.ts";

test("families read as people write them", () => {
  assert.equal(familyLabel("Krea2"), "Krea 2");
  assert.equal(familyLabel("MiniMaxH3Image"), "MiniMax H3 Image");
  assert.equal(familyLabel("WAN22_RelayVSR"), "Wan 2.2 RelayVSR");
  assert.equal(familyLabel("MageFlow"), "Mage Flow");
});

test("names already written for people stay as they are", () => {
  for (const name of ["Wan 2.2 5B", "SDXL", "Anima", "Illustrious"])
    assert.equal(familyLabel(name), name);
  assert.equal(familyLabel(null), "");
});

test("Civitai's SDXL 1.0 is the same family as SDXL", () => {
  assert.equal(familyLabel("SDXL 1.0"), familyLabel("SDXL"));
});
