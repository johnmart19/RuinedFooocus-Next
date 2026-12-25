import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { DownloadItem, GenerationJob } from "../../api/types.ts";
import { stillRunning } from "../stillRunning.ts";

const job = (job_id: number, status: string, more = {}) =>
  ({ job_id, status, prompt: "", checkpoint: "", progress: null, ...more }) as GenerationJob;
const file = (id: string, status: string, more = {}) =>
  ({ id, status, filename: `${id}.gguf`, progress: 0, ...more }) as DownloadItem;
const nothing = { jobs: {}, downloads: {}, chatReplying: false, bootstrap: null };
const t = (text: string) => text;

describe("what closing the app would end", () => {
  it("is nothing when everything is done or paused on the disk", () => {
    assert.deepEqual(stillRunning(nothing, t), []);
    assert.deepEqual(
      stillRunning(
        {
          ...nothing,
          jobs: { 1: job(1, "completed"), 2: job(2, "failed"), 3: job(3, "cancelled") },
          downloads: { a: file("a", "paused"), b: file("b", "completed") },
        },
        t,
      ),
      [],
    );
  });

  it("names jobs, downloads and a reply with how far they are", () => {
    const list = stillRunning(
      {
        bootstrap: null,
        chatReplying: true,
        jobs: {
          1: job(1, "running", { prompt: `a cat ${"x".repeat(80)}`, progress: 0.42 }),
          2: job(2, "queued", { prompt: "a dog\nin rain" }),
        },
        downloads: { a: file("a", "downloading", { progress: 0.999 }) },
      },
      t,
    );
    assert.equal(list[0].name, "Chat reply");
    assert.match(list[1].name, /^Images: a cat x+\.\.\.$/);
    assert.equal(list[1].detail, "42%");
    assert.deepEqual(list[2], { name: "Images: a dog in rain", detail: "Queued" });
    assert.deepEqual(list[3], { name: "Download: a.gguf", detail: "99%" });
  });
});
