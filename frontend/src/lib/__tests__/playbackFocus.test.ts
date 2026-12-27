import assert from "node:assert/strict";
import test from "node:test";
import { claimPlayback, releasePlayback } from "../playbackFocus.ts";

test("starting a sound stops the one before, and only that one", () => {
  const stopped: string[] = [];
  const first = () => void stopped.push("first");
  const second = () => void stopped.push("second");
  claimPlayback(first);
  claimPlayback(first);
  assert.deepEqual(stopped, []);
  claimPlayback(second);
  assert.deepEqual(stopped, ["first"]);
  releasePlayback(second);
  claimPlayback(first);
  assert.deepEqual(stopped, ["first"]);
});
