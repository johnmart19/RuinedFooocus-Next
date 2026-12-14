import type { GenerationJob } from "../api/types.ts";

/** Generation jobs by id. Several can be alive at once: a job queued behind
 * another, a job from another workspace or from an API client. */
export type JobMap = Record<number, GenerationJob>;

const KEEP = 30;

export function isActive(job: GenerationJob | null | undefined): job is GenerationJob {
  return !!job && (job.status === "queued" || job.status === "running");
}

function blank(id: number, timestamp: number): GenerationJob {
  return {
    job_id: id,
    status: "queued",
    prompt: "",
    checkpoint: "",
    width: 1024,
    height: 1024,
    image_number: 1,
    progress: 0,
    status_text: "Queued",
    preview_url: null,
    images: [],
    error: null,
    created_at: timestamp,
    finished_at: null,
  };
}

/** Newest first; a job that is still alive is never dropped. */
function prune(jobs: JobMap): JobMap {
  const all = Object.values(jobs).sort(newestFirst);
  if (all.length <= KEEP) return jobs;
  const kept = all.filter((job, index) => index < KEEP || isActive(job));
  return Object.fromEntries(kept.map((job) => [job.job_id, job]));
}

function newestFirst(a: GenerationJob, b: GenerationJob): number {
  return b.created_at - a.created_at || b.job_id - a.job_id;
}

/** The jobs after one backend event: an event changes only the job it names. */
export function applyJobEvent(
  jobs: JobMap,
  type: string,
  payload: Record<string, unknown>,
  timestamp: number,
): JobMap {
  const id = Number(payload.job_id);
  if (!type.startsWith("job.") || !Number.isFinite(id)) return jobs;
  const current = jobs[id] || blank(id, timestamp);
  let next: GenerationJob;
  if (type === "job.queued") {
    next = {
      ...current,
      prompt: current.prompt || String(payload.prompt || ""),
      checkpoint: current.checkpoint || String(payload.checkpoint || ""),
    };
  } else if (type === "job.progress") {
    next = {
      ...current,
      status: "running",
      progress: typeof payload.progress === "number" ? payload.progress : current.progress,
      status_text: String(payload.status_text || current.status_text),
      preview_url:
        typeof payload.preview_url === "string" ? payload.preview_url : current.preview_url,
    };
  } else if (type === "job.completed") {
    next = {
      ...current,
      status: "completed",
      progress: 1,
      status_text: "Completed",
      images: Array.isArray(payload.images) ? (payload.images as GenerationJob["images"]) : [],
      text: typeof payload.text === "string" ? payload.text : (current.text ?? null),
      finished_at: timestamp,
    };
  } else if (type === "job.failed" || type === "job.cancelled") {
    next = {
      ...current,
      status: type === "job.cancelled" ? "cancelled" : "failed",
      error: String(payload.error || (type === "job.cancelled" ? "Cancelled" : "Failed")),
      finished_at: timestamp,
    };
  } else {
    return jobs;
  }
  return prune({ ...jobs, [id]: next });
}

/** A job the page started (the server's reply), merged under what events
 * already reported, so a late reply never takes a job back to "queued". */
export function addJob(jobs: JobMap, job: GenerationJob): JobMap {
  return prune({ ...jobs, [job.job_id]: { ...job, ...jobs[job.job_id] } });
}

/** A fresh copy from the server (after a reconnect or for a job seen only by
 * its events); it replaces what the events left. */
export function refreshJob(jobs: JobMap, job: GenerationJob): JobMap {
  return prune({ ...jobs, [job.job_id]: { ...jobs[job.job_id], ...job } });
}

/** The newest job that passes ``accept``. */
export function latestJob(
  jobs: JobMap,
  accept: (job: GenerationJob) => boolean = () => true,
): GenerationJob | null {
  return Object.values(jobs).sort(newestFirst).find(accept) || null;
}

/** What the app-wide indicator follows: the newest running or queued job,
 * otherwise the newest job. */
export function headlineJob(jobs: JobMap): GenerationJob | null {
  return latestJob(jobs, isActive) || latestJob(jobs);
}
