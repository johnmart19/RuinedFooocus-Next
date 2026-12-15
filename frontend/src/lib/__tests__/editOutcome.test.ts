import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { editOutcome } from "../editOutcome.ts";

describe("the Editor's closing message", () => {
  it("says ready only after a successful run", () => {
    assert.equal(editOutcome("success", true), "ready");
    assert.equal(editOutcome("success", false), "done");
  });
  it("reports a failure as one, wherever you are", () => {
    assert.equal(editOutcome("failure", true), "failedAway");
    assert.equal(editOutcome("failure", false), "failed");
  });
  it("stays quiet when cancelled", () => {
    assert.equal(editOutcome("cancelled", true), null);
    assert.equal(editOutcome("cancelled", false), null);
  });
});
