import { useEffect, useRef, useState } from "react";
import { AlertTriangle, ExternalLink, Loader2, Square } from "lucide-react";
import { apiFetch, mediaUrl } from "@/api/client";
import type { GenerationJob } from "@/api/types";
import { AudioPreview } from "@/components/media/AudioPreview";
import { HandoffActions } from "@/components/media/HandoffActions";
import { Model3DPreview } from "@/components/media/Model3DPreview";
import { JobProgressBar } from "@/components/ui/JobProgressBar";
import { useI18n } from "@/i18n/useI18n";
import { errorWords } from "@/lib/errorWords";
import { cancelJob } from "@/lib/stopJob";
import { useAppStore } from "@/stores/useAppStore";

const VIDEO = /\.(mp4|webm|mov|mkv|gif)$/i;
const AUDIO = /\.(wav|mp3|flac|ogg|opus|m4a)$/i;
const MODEL = /\.(glb|gltf|obj|stl|ply|3mf|splat|ksplat|spz|sog)$/i;
const DONE = new Set(["completed", "failed", "cancelled"]);

/**
 * A job a Chat media tool started (video, 3D, audio): its progress while it runs,
 * then its results with the matching player or viewer.
 */
export function ChatJobCard({
  jobId,
  onOpenEditor,
  onDone,
}: {
  jobId: number;
  onOpenEditor: (pathOrUrl: string) => void;
  /** Called when the job completed, and again each time the card comes back on screen. */
  onDone?: (job: GenerationJob) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [job, setJob] = useState<GenerationJob | null>(null);
  const [missing, setMissing] = useState(false);
  const [stopping, setStopping] = useState(false);
  const onDoneRef = useRef(onDone);
  useEffect(() => {
    onDoneRef.current = onDone;
  }, [onDone]);

  useEffect(() => {
    let alive = true;
    let timer = 0;
    const poll = async () => {
      // -1: a job of an earlier backend run (a restored chat): nothing to ask for.
      if (jobId < 0) {
        setMissing(true);
        return;
      }
      try {
        const next = await apiFetch<GenerationJob>(`/api/v1/generation/jobs/${jobId}`);
        if (!alive) return;
        setJob(next);
        if (!DONE.has(next.status)) timer = window.setTimeout(poll, 1500);
        else if (next.status === "completed") onDoneRef.current?.(next);
      } catch (error) {
        if (!alive) return;
        // Only a job the server does not know is gone; one that is busy, or that asks for
        // a new sign-in, is asked again.
        if ((error as { status?: number }).status === 404) setMissing(true);
        else timer = window.setTimeout(poll, 3000);
      }
    };
    void poll();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [jobId]);

  const shell =
    "my-3 first:mt-0 max-w-lg rounded-xl border border-[var(--rf-border)] bg-[var(--rf-bg-panel)] p-3 text-[0.8125rem] space-y-2.5";
  if (missing) {
    return (
      <div className={`${shell} text-[var(--rf-text-muted)]`}>
        {t("This job is no longer available.")}
      </div>
    );
  }
  if (!job || !DONE.has(job.status)) {
    const progress = Math.max(0, Math.min(1, job?.progress ?? 0));
    const label = t(job?.status_text || "Queued");
    return (
      <div className={shell} aria-live="polite">
        <div className="flex items-center gap-2 text-[var(--rf-text-muted)]">
          <Loader2 className="h-4 w-4 animate-spin shrink-0" />
          <span className="truncate flex-1 min-w-0">{stopping ? t("Stopping...") : label}</span>
          <button
            type="button"
            disabled={stopping}
            onClick={() => {
              setStopping(true);
              cancelJob(jobId).catch((error: unknown) => {
                setStopping(false);
                pushToast("error", error instanceof Error ? error.message : t("Cancel failed."));
              });
            }}
            className="rf-btn-secondary inline-flex h-8 shrink-0 cursor-pointer items-center gap-1.5 px-2.5 text-xs"
          >
            <Square className="w-3 h-3 fill-current" />
            {t("Stop")}
          </button>
        </div>
        <JobProgressBar progress={job?.progress ? progress : null} label={label} />
      </div>
    );
  }
  if (job.status !== "completed") {
    return (
      <div className={shell}>
        {job.status === "cancelled" ? (
          <span className="text-[var(--rf-text-muted)]">{t("Cancelled")}</span>
        ) : (
          <div role="alert" className="flex items-start gap-2 text-[var(--rf-danger)]">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span className="min-w-0 break-words">{errorWords(t, job.error || "Failed")}</span>
          </div>
        )}
      </div>
    );
  }
  return (
    <div className={shell}>
      {job.images.map((item) => {
        const name = item.filename || item.path;
        const url = item.url || item.path;
        return (
          <div key={item.path} className="space-y-1.5">
            {MODEL.test(name) ? (
              <div className="h-96">
                <Model3DPreview path={item.path} url={url} filename={item.filename} fill />
              </div>
            ) : AUDIO.test(name) ? (
              <AudioPreview url={url} filename={item.filename} />
            ) : VIDEO.test(name) && !/\.gif$/i.test(name) ? (
              <video src={mediaUrl(url)} controls className="max-h-96 w-full rounded-lg" />
            ) : (
              <img
                src={mediaUrl(url)}
                alt={name}
                className="max-h-96 max-w-full rounded-lg border border-[var(--rf-border)] object-contain"
              />
            )}
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => onOpenEditor(item.path)}
                className="rf-btn-ghost inline-flex h-8 cursor-pointer items-center gap-1.5 px-2 text-xs"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                <span>{t("Open in Editor")}</span>
              </button>
              <HandoffActions
                file={{ path: item.path, url, filename: item.filename }}
                buttonClassName="rf-btn-ghost inline-flex h-8 cursor-pointer items-center gap-1.5 px-2 text-xs"
                iconClassName="h-3.5 w-3.5"
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
