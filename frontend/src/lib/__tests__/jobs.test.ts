import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { addJob, applyJobEvent, headlineJob, latestJob, type JobMap } from "../jobs.ts";

const queued = (jobs: JobMap, id: number, checkpoint: string, at: number) =>
  applyJobEvent(jobs, "job.queued", { job_id: id, checkpoint, prompt: `p${id}` }, at);

describe("jobs by id", () => {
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
});
