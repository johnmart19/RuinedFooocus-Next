import { useEffect, useRef, useState } from "react";
import { ExternalLink, Loader2, Square } from "lucide-react";
import { apiFetch, mediaUrl } from "@/api/client";
import type { GenerationJob } from "@/api/types";
import { AudioPreview } from "@/components/media/AudioPreview";
import { HandoffActions } from "@/components/media/HandoffActions";
import { Model3DPreview } from "@/components/media/Model3DPreview";
import { useI18n } from "@/i18n/useI18n";
import { cancelJob } from "@/lib/stopJob";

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
  /** Called once when the job completed (Chat reviews the result). */
  onDone?: (job: GenerationJob) => void;
}) {
  const { t } = useI18n();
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
      } catch {
        if (alive) setMissing(true);
      }
    };
    void poll();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [jobId]);

  const shell =
    "my-2 max-w-md rounded-lg border border-[var(--rf-border)] bg-[var(--rf-bg-input)] p-2.5 text-xs space-y-2";
  if (missing) {
    return <div className={shell}>{t("This job is no longer available.")}</div>;
  }
  if (!job || !DONE.has(job.status)) {
    const progress = Math.max(0, Math.min(1, job?.progress ?? 0));
    return (
      <div className={shell} aria-live="polite">
        <div className="flex items-center gap-2 text-[var(--rf-text-muted)]">
          <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
          <span className="truncate flex-1 min-w-0">
            {stopping ? t("Stopping...") : job?.status_text || t("Queued")}
          </span>
          <button
            type="button"
            disabled={stopping}
            onClick={() => {
              setStopping(true);
              cancelJob(jobId).catch(() => setStopping(false));
            }}
            className="rf-btn-secondary shrink-0 px-2 py-0.5 text-[0.6875rem] inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
          >
            <Square className="w-3 h-3 fill-current" />
            {t("Stop")}
          </button>
        </div>
        <div className="h-1.5 rounded-full bg-[var(--rf-border)] overflow-hidden">
          <div
            className="h-full bg-[var(--rf-accent)] transition-[width]"
            style={{ width: `${Math.round(progress * 100)}%` }}
          />
        </div>
      </div>
    );
  }
  if (job.status !== "completed") {
    return (
      <div className={shell}>
        <span className="text-[var(--rf-danger)]">
          {job.status === "cancelled" ? t("Cancelled") : job.error || t("Failed")}
        </span>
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
              <video src={mediaUrl(url)} controls className="max-h-72 w-full rounded-lg" />
            ) : (
              <img
                src={mediaUrl(url)}
                alt={name}
                className="max-h-72 rounded-lg border border-[var(--rf-border)] object-contain"
              />
            )}
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => onOpenEditor(item.path)}
                className="rf-btn-secondary px-2 py-0.5 text-[0.6875rem] inline-flex items-center gap-1 cursor-pointer"
              >
                <ExternalLink className="w-3 h-3" />
                <span>{t("Open in Editor")}</span>
              </button>
              <HandoffActions
                file={{ path: item.path, url, filename: item.filename }}
                buttonClassName="rf-btn-secondary px-2 py-0.5 text-[0.6875rem] inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
                iconClassName="w-3 h-3"
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
