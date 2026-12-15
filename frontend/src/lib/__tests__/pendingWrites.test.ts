import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { pendingWrites, queueWrite, writesSettled } from "../pendingWrites.ts";

const later = <T>(ms: number, value: T) =>
  new Promise<T>((resolve) => setTimeout(() => resolve(value), ms));

describe("settings writes", () => {
  it("run in order, so the last edit is the one kept", async () => {
    const applied: number[] = [];
    // The first write's response is slower: it still finishes first.
    const first = queueWrite(() => later(30, 4.5).then((v) => applied.push(v)));
    const second = queueWrite(() => later(1, 5.5).then((v) => applied.push(v)));
    await Promise.all([first, second]);
    assert.deepEqual(applied, [4.5, 5.5]);
  });

  it("a run waits for every write, including ones queued while waiting", async () => {
    let done = 0;
    void queueWrite(() => later(10, 0).then(() => done++));
    const waiting = writesSettled();
    void queueWrite(() => later(10, 0).then(() => done++));
    await waiting;
    assert.equal(done, 2);
    assert.equal(pendingWrites(), 0);
  });

  it("a failed write does not block the next", async () => {
    const failed = queueWrite(() => Promise.reject(new Error("offline")));
    const next = queueWrite(() => later(1, "ok"));
    await assert.rejects(failed);
    assert.equal(await next, "ok");
  });
});
