import { apiFetch } from "@/api/client";

/** Stop one generation job: the one a page shows, never another workspace's or
 * an API client's (the server's /generation/stop cancels every active job). */
/** Pause a running job at its next sampling step (its models stay loaded), or resume it. */
export async function setJobPaused(jobId: number | string, paused: boolean): Promise<void> {
  const action = paused ? "pause" : "resume";
  await apiFetch(`/api/v1/generation/jobs/${encodeURIComponent(String(jobId))}/${action}`, {
    method: "POST",
  });
}

export async function cancelJob(jobId: number | string): Promise<void> {
  await apiFetch(`/api/v1/generation/jobs/${encodeURIComponent(String(jobId))}/cancel`, {
    method: "POST",
  });
}
