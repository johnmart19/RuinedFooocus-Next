import assert from "node:assert/strict";
import { test } from "node:test";
import { changeVolume, playbackGain, playbackVolume, subscribeVolume } from "../playbackVolume.ts";

test("preview mute remembers the previous level and updates active players", () => {
  const changes: number[] = [];
  const off = subscribeVolume(() => changes.push(playbackGain()));
  changeVolume(36);
  changeVolume(0);
  assert.deepEqual(playbackVolume(), { level: 36, muted: true });
  changeVolume(playbackVolume().level);
  changeVolume(NaN);
  changeVolume(140);
  off();
  changeVolume(99);
  assert.deepEqual(changes, [0.36, 0, 0.36, 1]);
});
