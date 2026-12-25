import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  addJob,
  applyJobEvent,
  headlineJob,
  latestJob,
  loseJob,
  pageJob,
  queueOrder,
  refreshJob,
  type JobMap,
} from "../jobs.ts";
import { jobPlace, jobPlaceOf, placeKey } from "../jobPlace.ts";

const queued = (jobs: JobMap, id: number, checkpoint: string, at: number) =>
  applyJobEvent(jobs, "job.queued", { job_id: id, checkpoint, prompt: `p${id}` }, at);

describe("jobs by id", () => {
  it("the running job leads, then those that wait in their order", () => {
    let jobs = queued({}, 1, "anima.safetensors", 1);
    jobs = queued(jobs, 2, "krea.safetensors", 2);
    jobs = queued(jobs, 3, "wai.safetensors", 3);
    jobs = applyJobEvent(jobs, "job.progress", { job_id: 2, progress: 0.5 }, 4);
    assert.deepEqual(
      queueOrder(jobs).map((job) => job.job_id),
      [2, 1, 3],
    );
    assert.equal(headlineJob(jobs)?.job_id, 2);
    jobs = applyJobEvent(jobs, "job.completed", { job_id: 2, images: [] }, 5);
    assert.deepEqual(
      queueOrder(jobs).map((job) => job.job_id),
      [1, 3],
    );
  });

  it("a job of a server that was restarted is over, a finished one keeps its result", () => {
    let jobs = queued(queued({}, 1, "a", 1), 2, "a", 2);
    jobs = applyJobEvent(jobs, "job.completed", { job_id: 2, images: [{ path: "a.png" }] }, 3);
    jobs = loseJob(loseJob(loseJob(jobs, 1), 2), 9);
    assert.equal(jobs[1].status, "failed");
    assert.match(jobs[1].error || "", /restarted/);
    assert.equal(jobs[2].status, "completed");
    assert.deepEqual(queueOrder(jobs), []);
  });

  it("a page shows its running job before the one that waits, and keeps a result after a stop", () => {
    const mine = (job: { checkpoint: string }) => job.checkpoint === "a";
    let jobs = queued(queued(queued({}, 1, "a", 1), 2, "a", 2), 3, "b", 3);
    jobs = applyJobEvent(jobs, "job.progress", { job_id: 1, progress: 0.5 }, 4);
    assert.equal(pageJob(jobs, mine)?.job_id, 1);
    jobs = applyJobEvent(jobs, "job.paused", { job_id: 1 }, 5);
    assert.equal(pageJob(jobs, mine)?.job_id, 1);
    assert.equal(headlineJob(jobs)?.job_id, 1);
    jobs = applyJobEvent(jobs, "job.completed", { job_id: 1, images: [{ path: "a.png" }] }, 6);
    assert.equal(pageJob(jobs, mine)?.job_id, 2);
    jobs = applyJobEvent(jobs, "job.cancelled", { job_id: 2 }, 7);
    assert.equal(pageJob(jobs, mine)?.job_id, 1);
    jobs = applyJobEvent(queued(jobs, 4, "a", 8), "job.failed", { job_id: 4, error: "x" }, 9);
    assert.equal(pageJob(jobs, mine)?.job_id, 4);
    assert.equal(
      pageJob(jobs, (job) => job.checkpoint === "c"),
      null,
    );
  });

  it("a job finishing leaves the job queued behind it alone", () => {
    let jobs = queued({}, 1, "audiocpp:music", 1);
    jobs = applyJobEvent(jobs, "job.progress", { job_id: 1, progress: 0.5 }, 2);
    jobs = queued(jobs, 2, "anima.safetensors", 3);
    jobs = applyJobEvent(jobs, "job.completed", { job_id: 1, images: [{ path: "a.wav" }] }, 4);
    assert.equal(jobs[1].status, "completed");
    assert.deepEqual(jobs[1].images, [{ path: "a.wav" }]);
    assert.equal(jobs[2].status, "queued");
    assert.deepEqual(jobs[2].images, []);
    assert.equal(jobs[2].checkpoint, "anima.safetensors");
  });

  it("a cancel or failure changes only the job it names", () => {
    let jobs = queued(queued({}, 1, "a", 1), 2, "b", 2);
    jobs = applyJobEvent(jobs, "job.cancelled", { job_id: 2 }, 3);
    assert.equal(jobs[2].status, "cancelled");
    assert.equal(jobs[1].status, "queued");
    jobs = applyJobEvent(jobs, "job.failed", { job_id: 1, error: "boom" }, 4);
    assert.equal(jobs[1].error, "boom");
  });

  it("a late reply from starting the job does not undo its progress", () => {
    let jobs = queued({}, 5, "a", 1);
    jobs = applyJobEvent(jobs, "job.progress", { job_id: 5, progress: 0.2 }, 2);
    jobs = addJob(jobs, { ...jobs[5], status: "queued", progress: 0 });
    assert.equal(jobs[5].status, "running");
    assert.equal(jobs[5].progress, 0.2);
  });

  it("completed results keep their text", () => {
    let jobs = queued({}, 1, "audiocpp:asr", 1);
    jobs = applyJobEvent(jobs, "job.completed", { job_id: 1, images: [], text: "hello" }, 2);
    assert.equal(jobs[1].text, "hello");
  });

  it("clears a download's percentage when audio inference has no measured total", () => {
    let jobs = queued({}, 5, "audiocpp:music", 1);
    jobs = applyJobEvent(jobs, "job.progress", { job_id: 5, progress: 1 }, 2);
    jobs = applyJobEvent(
      jobs,
      "job.progress",
      { job_id: 5, progress: null, status_text: "Generating music tokens..." },
      3,
    );
    assert.equal(jobs[5].progress, null);
    assert.equal(jobs[5].status_text, "Generating music tokens...");
  });

  it("each workspace finds its own latest job; the indicator follows a running one", () => {
    let jobs = queued({}, 1, "audiocpp:music", 1);
    jobs = applyJobEvent(jobs, "job.progress", { job_id: 1 }, 2);
    jobs = queued(jobs, 2, "anima.safetensors", 3);
    jobs = applyJobEvent(jobs, "job.completed", { job_id: 2, images: [] }, 4);
    const audio = latestJob(jobs, (job) => job.checkpoint.startsWith("audiocpp:"));
    const images = latestJob(jobs, (job) => !job.checkpoint.startsWith("audiocpp:"));
    assert.equal(audio?.job_id, 1);
    assert.equal(images?.job_id, 2);
    assert.equal(headlineJob(jobs)?.job_id, 1);
  });

  it("keeps a bounded history but never drops a running job", () => {
    let jobs = queued({}, 0, "a", 0);
    for (let id = 1; id <= 40; id += 1) {
      jobs = applyJobEvent(queued(jobs, id, "a", id), "job.completed", { job_id: id }, id);
    }
    assert.equal(Object.keys(jobs).length, 31);
    assert.equal(jobs[0].status, "queued");
  });

  it("a late refresh with an older snapshot keeps a finished job and its file", () => {
    let jobs = queued({}, 9, "a", 100);
    const stale = { ...jobs[9] };
    jobs = applyJobEvent(jobs, "job.completed", { job_id: 9, images: [{ path: "x.png" }] }, 105);
    jobs = refreshJob(jobs, stale);
    assert.equal(jobs[9].status, "completed");
    assert.deepEqual(jobs[9].images, [{ path: "x.png" }]);
  });

  it("a newer refresh still moves a job forward", () => {
    let jobs = queued({}, 9, "a", 100);
    jobs = refreshJob(jobs, { ...jobs[9], status: "failed", error: "boom" });
    assert.equal(jobs[9].status, "failed");
  });

  it("a server restart that reuses an id starts a new job", () => {
    let jobs = queued({}, 1, "a", 100);
    jobs = applyJobEvent(jobs, "job.completed", { job_id: 1, images: [{ path: "old.png" }] }, 101);
    jobs = queued(jobs, 1, "b", 5000);
    assert.equal(jobs[1].status, "queued");
    assert.equal(jobs[1].checkpoint, "b");
    assert.deepEqual(jobs[1].images, []);
    const reply = { ...jobs[1], created_at: 9000, checkpoint: "c" };
    jobs = addJob(jobs, reply);
    assert.equal(jobs[1].checkpoint, "c");
    jobs = refreshJob(jobs, { ...reply, created_at: 20000, status: "running" });
    assert.equal(jobs[1].created_at, 20000);
  });
});

describe("which page a job belongs to", () => {
  const bootstrap = {
    checkpoints: [
      { value: "ace.safetensors", label: "ACE", kind: "audio" },
      { value: "wan.safetensors", label: "Wan", kind: "video" },
    ],
  } as never;
  const job = (checkpoint: string, origin: "create" | "editor" | "api") => ({
    ...queued({}, 1, checkpoint, 1)[1],
    origin,
  });

  it("separates the two audio engines", () => {
    assert.equal(
      jobPlace(job("ace.safetensors", "create"), bootstrap),
      placeKey("audio", "comfyui"),
    );
    assert.equal(jobPlace(job("audiocpp:kokoro@tts", "create"), bootstrap), "audio:audiocpp");
  });

  it("shows only Create's own jobs on Create", () => {
    assert.equal(jobPlace(job("wan.safetensors", "editor"), bootstrap), null);
    assert.equal(jobPlace(job("wan.safetensors", "api"), bootstrap), null);
    assert.equal(jobPlace(job("wan.safetensors", "create"), bootstrap), "video");
  });

  it("the indicator opens Process for an Editor job, with its engine", () => {
    assert.deepEqual(jobPlaceOf(job("audiocpp:x@vc", "editor"), bootstrap), {
      workspace: "audio",
      audioEngine: "audiocpp",
      task: "process",
    });
  });

  it("a queued event records the origin", () => {
    const jobs = applyJobEvent(
      {},
      "job.queued",
      { job_id: 3, checkpoint: "a", origin: "editor" },
      1,
    );
    assert.equal(jobs[3].origin, "editor");
  });
});

describe("progress line", () => {
  it("separates the speed and time left from what is happening", async () => {
    const { splitPace } = await import("../jobs.ts");
    assert.deepEqual(splitPace("Re-Inverting Career Ladder - 11/30 · 2.41 it/s · ETA 0:08"), {
      label: "Re-Inverting Career Ladder - 11/30",
      pace: "2.41 it/s · ETA 0:08",
    });
    assert.deepEqual(splitPace("Writing the prompt · 120 tokens · 18.20 tok/s"), {
      label: "Writing the prompt · 120 tokens",
      pace: "18.20 tok/s",
    });
    assert.deepEqual(splitPace("Decoding and saving the image..."), {
      label: "Decoding and saving the image...",
      pace: "",
    });
  });
});

describe("paused jobs", () => {
  it("stay active while paused and run again on resume", async () => {
    const { applyJobEvent, isActive } = await import("../jobs.ts");
    let jobs = applyJobEvent({}, "job.progress", { job_id: 9, progress: 0.3 }, 1);
    jobs = applyJobEvent(jobs, "job.paused", { job_id: 9 }, 2);
    assert.equal(jobs[9].status, "paused");
    assert.equal(isActive(jobs[9]), true);
    assert.equal(jobs[9].progress, 0.3);
    jobs = applyJobEvent(jobs, "job.resumed", { job_id: 9 }, 3);
    assert.equal(jobs[9].status, "running");
    jobs = applyJobEvent(jobs, "job.cancelled", { job_id: 9 }, 4);
    assert.equal(isActive(jobs[9]), false);
  });
});

describe("job duration", () => {
  it("reads seconds, minutes and hours", async () => {
    const { jobDuration } = await import("../jobs.ts");
    assert.equal(jobDuration({ created_at: 100, finished_at: 134.4 }), "34 s");
    assert.equal(jobDuration({ created_at: 0, finished_at: 125 }), "2:05");
    assert.equal(jobDuration({ created_at: 0, finished_at: 3725 }), "1:02:05");
    assert.equal(jobDuration({ created_at: 10, finished_at: null }), null);
  });
});
