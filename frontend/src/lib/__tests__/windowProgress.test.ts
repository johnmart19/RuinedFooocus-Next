import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { GenerationJob } from "../../api/types.ts";
import { windowProgress } from "../windowProgress.ts";

const labels = { paused: "Paused", queued: "Queued" };
const job = (status: GenerationJob["status"], progress: number | null) =>
  ({ job_id: 1, status, progress }) as GenerationJob;

describe("taskbar and title", () => {
  it("follows the job in progress", () => {
    assert.deepEqual(windowProgress(null, labels), { status: "none", title: "RuinedFooocus" });
    assert.deepEqual(windowProgress(job("running", 0.424), labels), {
      status: "normal",
      progress: 42,
      title: "42% · RuinedFooocus",
    });
    assert.equal(windowProgress(job("running", null), labels).status, "indeterminate");
    assert.deepEqual(windowProgress(job("paused", 0.5), labels), {
      status: "paused",
      progress: 50,
      title: "Paused · RuinedFooocus",
    });
    assert.equal(windowProgress(job("queued", null), labels).title, "Queued · RuinedFooocus");
    assert.equal(windowProgress(job("completed", 1), labels).status, "none");
  });
});
