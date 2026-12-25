import { test } from "node:test";
import assert from "node:assert/strict";
import { onOffChoice } from "../onOffChoice.ts";

test("off and one other choice become a tick box, real choices stay a list", () => {
  assert.deepEqual(onOffChoice(["enable", "disable"]), {
    on: "enable",
    off: "disable",
    plain: true,
  });
  assert.deepEqual(onOffChoice(["off", "flash_attention"]), {
    on: "flash_attention",
    off: "off",
    plain: false,
  });
  assert.equal(onOffChoice(["left", "right"]), null);
  assert.equal(onOffChoice(["Off", "Best of 2", "Best of 3"]), null);
  assert.equal(onOffChoice(undefined), null);
});
