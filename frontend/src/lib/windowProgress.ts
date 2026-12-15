import type { GenerationJob } from "@/api/types";

export type TaskbarStatus = "none" | "normal" | "indeterminate" | "paused";

/** What the taskbar button and window title say about the job in progress, so a
 * minimised window or another tab still shows how far it is. */
export function windowProgress(
  job: GenerationJob | null,
  labels: { paused: string; queued: string },
  app = "RuinedFooocus",
): { status: TaskbarStatus; progress?: number; title: string } {
  if (!job) return { status: "none", title: app };
  if (job.status === "paused") {
    const progress = percent(job.progress);
    return { status: "paused", progress: progress ?? 0, title: `${labels.paused} · ${app}` };
  }
  if (job.status === "queued")
    return { status: "indeterminate", title: `${labels.queued} · ${app}` };
  if (job.status === "running") {
    const progress = percent(job.progress);
    return progress == null
      ? { status: "indeterminate", title: app }
      : { status: "normal", progress, title: `${progress}% · ${app}` };
  }
  return { status: "none", title: app };
}

function percent(value: number | null | undefined): number | undefined {
  return typeof value === "number"
    ? Math.max(0, Math.min(100, Math.round(value * 100)))
    : undefined;
}
