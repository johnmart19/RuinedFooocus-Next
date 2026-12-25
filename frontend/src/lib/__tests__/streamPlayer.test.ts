import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { StreamPlayer, type AudioContextLike } from "../streamPlayer.ts";

/** A stand-in audio context that records what was started. */
function fakeContext(state: "running" | "suspended" = "running") {
  const started: number[] = [];
  let resumed = 0;
  const ctx = {
    state,
    currentTime: 0,
    destination: {},
    resume: async () => {
      resumed += 1;
      ctx.state = "running";
    },
    decodeAudioData: async (data: ArrayBuffer) =>
      ({ duration: 0.5, marker: new Uint8Array(data)[0] }) as unknown as AudioBuffer,
    createBufferSource: () => {
      const source = {
        buffer: null as unknown as { marker: number } | null,
        onended: null as null | (() => void),
        connect: () => {},
        start: () => started.push(source.buffer!.marker),
        stop: () => {},
      };
      return source;
    },
  };
  return {
    ctx: ctx as unknown as AudioContextLike,
    started,
    resumed: () => resumed,
  };
}

/** A one-byte "chunk" whose byte identifies it in ``started``. */
const chunk = (marker: number) => btoa(String.fromCharCode(marker));

describe("stream player", () => {
  it("a job stays silent after Stop playback, even when more chunks arrive", async () => {
    const audio = fakeContext();
    const player = new StreamPlayer(() => audio.ctx);
    player.push(42, 0, chunk(1));
    await player.settled();
    player.stop(42);
    player.push(42, 1, chunk(2));
    await player.settled();
    assert.deepEqual(audio.started, [1]);
    assert.equal(player.snapshot().jobId, null);
  });

  it("plays a new job that has the number of an earlier one", async () => {
    const audio = fakeContext();
    const player = new StreamPlayer(() => audio.ctx);
    player.push(1, 0, chunk(1));
    await player.settled();
    player.stop(2);
    // The backend was restarted and counts from 1 again.
    for (const job of [1, 2]) {
      player.begin(job);
      player.push(job, 0, chunk(10 + job));
      await player.settled();
    }
    assert.deepEqual(audio.started, [1, 11, 12]);
  });

  it("a cancel before any chunk also keeps the job silent", async () => {
    const audio = fakeContext();
    const player = new StreamPlayer(() => audio.ctx);
    player.stop(7);
    player.push(7, 0, chunk(1));
    await player.settled();
    assert.deepEqual(audio.started, []);
  });

  it("another job still plays after one was stopped", async () => {
    const audio = fakeContext();
    const player = new StreamPlayer(() => audio.ctx);
    player.push(42, 0, chunk(1));
    player.stop(42);
    player.push(43, 0, chunk(3));
    await player.settled();
    assert.deepEqual(audio.started, [3]);
    assert.equal(player.snapshot().jobId, 43);
  });

  it("a repeated chunk plays once", async () => {
    const audio = fakeContext();
    const player = new StreamPlayer(() => audio.ctx);
    player.push(1, 0, chunk(1));
    player.push(1, 0, chunk(1));
    player.push(1, 1, chunk(2));
    await player.settled();
    assert.deepEqual(audio.started, [1, 2]);
    assert.equal(player.snapshot().chunks, 2);
  });

  it("a suspended context is resumed before playing", async () => {
    const audio = fakeContext("suspended");
    const player = new StreamPlayer(() => audio.ctx);
    player.push(1, 0, chunk(5));
    await player.settled();
    assert.equal(audio.resumed(), 1);
    assert.deepEqual(audio.started, [5]);
  });
});
