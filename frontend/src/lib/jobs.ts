import type { GenerationJob } from "../api/types.ts";

/** Generation jobs by id. Several can be alive at once: a job queued behind
 * another, a job from another workspace or from an API client. */
export type JobMap = Record<number, GenerationJob>;

const KEEP = 30;

export function isActive(job: GenerationJob | null | undefined): job is GenerationJob {
  return !!job && (job.status === "queued" || job.status === "running" || job.status === "paused");
}

/** How far along a status is: a job only ever moves forward. */
function stage(job: GenerationJob): number {
  return job.status === "queued" ? 0 : job.status === "running" || job.status === "paused" ? 1 : 2;
}

/** Whether ``other`` describes the same run as ``known``. A server restart reuses
 * job ids, so an id alone is not enough: the creation times must agree (a job
 * seen only by its events has no reliable creation time yet). */
function sameRun(known: GenerationJob, other: { created_at: number }): boolean {
  return !known.checkpoint || Math.abs(known.created_at - other.created_at) < 60;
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
  const known = jobs[id];
  // A queued event always starts a run: an older finished job with the same id
  // (from before a server restart) is replaced, not continued.
  const current =
    known &&
    (type !== "job.queued" || (isActive(known) && sameRun(known, { created_at: timestamp })))
      ? known
      : blank(id, timestamp);
  let next: GenerationJob;
  if (type === "job.queued") {
    next = {
      ...current,
      prompt: current.prompt || String(payload.prompt || ""),
      checkpoint: current.checkpoint || String(payload.checkpoint || ""),
      origin: current.origin || (payload.origin as GenerationJob["origin"]) || "api",
      width: Number(payload.width) || current.width,
      height: Number(payload.height) || current.height,
    };
  } else if (type === "job.progress") {
    next = {
      ...current,
      // A preview already on its way when the job paused leaves it paused.
      status: current.status === "paused" ? "paused" : "running",
      progress:
        typeof payload.progress === "number" || payload.progress === null
          ? payload.progress
          : current.progress,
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
      seed: typeof payload.seed === "number" ? payload.seed : (current.seed ?? null),
      details:
        payload.details && typeof payload.details === "object"
          ? (payload.details as Record<string, unknown>)
          : (current.details ?? null),
      finished_at: timestamp,
    };
  } else if (type === "job.notice") {
    next = { ...current, notice: String(payload.notice || "") || null };
  } else if (type === "job.paused" || type === "job.resumed") {
    next = { ...current, status: type === "job.paused" ? "paused" : "running" };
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
  const known = jobs[job.job_id];
  const merged = known && sameRun(known, job) ? { ...job, ...known } : job;
  return prune({ ...jobs, [job.job_id]: merged });
}

/** A copy from the server (after a reconnect, or for a job seen only by its
 * events). A copy older than what events already reported never takes the job
 * back (a finished job keeps its status and files); a different run with the
 * same id replaces it. */
export function refreshJob(jobs: JobMap, job: GenerationJob): JobMap {
  const known = jobs[job.job_id];
  if (!known || !sameRun(known, job)) return prune({ ...jobs, [job.job_id]: job });
  if (stage(job) < stage(known)) return jobs;
  const merged = { ...known, ...job };
  if (!job.images?.length && known.images.length) merged.images = known.images;
  return prune({ ...jobs, [job.job_id]: merged });
}

/** A job the server no longer knows: RF was closed or restarted while it worked. */
export function loseJob(jobs: JobMap, id: number): JobMap {
  const known = jobs[id];
  if (!known || !isActive(known)) return jobs;
  return {
    ...jobs,
    [id]: {
      ...known,
      status: "failed",
      error: "RuinedFooocus was restarted before this job finished. Start it again.",
      finished_at: null,
    },
  };
}

/** The newest job that passes ``accept``. */
export function latestJob(
  jobs: JobMap,
  accept: (job: GenerationJob) => boolean = () => true,
): GenerationJob | null {
  return Object.values(jobs).sort(newestFirst).find(accept) || null;
}

/** What the app-wide indicator follows: the running job, then the next that waits,
 * otherwise the newest job. */
export function headlineJob(jobs: JobMap): GenerationJob | null {
  return queueOrder(jobs)[0] || latestJob(jobs);
}

/** The job a page shows: what works or waits for it, else its newest result. A stopped job
 * made nothing, so the result before it stays. */
export function pageJob(
  jobs: JobMap,
  accept: (job: GenerationJob) => boolean,
): GenerationJob | null {
  return (
    queueOrder(jobs).find(accept) ||
    latestJob(jobs, (job) => job.status !== "cancelled" && accept(job)) ||
    latestJob(jobs, accept)
  );
}

/** Jobs that run or wait, in the order they are done. */
export function queueOrder(jobs: JobMap): GenerationJob[] {
  const rank = (job: GenerationJob) =>
    job.status === "running" ? 0 : job.status === "paused" ? 1 : 2;
  return Object.values(jobs)
    .filter(isActive)
    .sort((a, b) => rank(a) - rank(b) || a.job_id - b.job_id);
}

const PACE = /(\bit\/s|\bs\/it|\btok\/s|^ETA\s)/;

/** A progress line split into what is happening and how fast ("2.41 it/s",
 * "ETA 0:05", "18.20 tok/s"), so the speed can sit beside the percentage
 * instead of being cut off at the end of a long line. */
export function splitPace(text: string): { label: string; pace: string } {
  const parts = text.split(" · ");
  const pace = parts.filter((part) => PACE.test(part));
  const label = parts.filter((part) => !PACE.test(part)).join(" · ");
  return { label, pace: pace.join(" · ") };
}

/** How long a finished job took, from queueing to its result: "34 s", "2:05",
 * "1:02:05"; null without both times. */
export function jobDuration(
  job: Pick<GenerationJob, "created_at" | "finished_at"> | null,
): string | null {
  if (!job || job.finished_at == null || job.created_at == null) return null;
  if (job.finished_at < job.created_at) return null;
  const seconds = Math.round(job.finished_at - job.created_at);
  if (seconds < 60) return `${seconds} s`;
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = String(seconds % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}
