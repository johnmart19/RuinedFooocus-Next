import { apiFetch } from "@/api/client";

/** Stop one generation job: the one a page shows, never another workspace's or
 * an API client's (the server's /generation/stop cancels every active job). */
export async function cancelJob(jobId: number | string): Promise<void> {
  await apiFetch(`/api/v1/generation/jobs/${encodeURIComponent(String(jobId))}/cancel`, {
    method: "POST",
  });
}
