import React, { useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import { ArrowRight, Loader2, Sparkles, Square, X } from "lucide-react";
import { mediaUrl } from "@/api/client";
import type { GenerationJob } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { queueOrder } from "@/lib/jobs";
import { cancelJob } from "@/lib/stopJob";
import { useAppStore } from "@/stores/useAppStore";

const modelName = (checkpoint: string) =>
  (checkpoint.split(/[\\/]/).pop() || checkpoint).replace(/\.(safetensors|gguf|sft)$/i, "");

/** What RF is working on and what waits, whichever page or program started it: model,
 * size, step, live preview, and Stop. */
export const JobsPopover: React.FC<{
  open: boolean;
  onClose: () => void;
  onOpenJob: (job: GenerationJob) => void;
}> = ({ open, onClose, onOpenJob }) => {
  const { t } = useI18n();
  const jobs = useAppStore((s) => s.jobs);
  const pushToast = useAppStore((s) => s.pushToast);
  const panelRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onMouseDown = (event: MouseEvent) => {
      const target = event.target as Node | null;
      if (panelRef.current?.contains(target)) return;
      if (target instanceof Element && target.closest("[data-jobs-trigger]")) return;
      onClose();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("mousedown", onMouseDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onMouseDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open, onClose]);

  if (!open) return null;
  const queue = queueOrder(jobs);

  return createPortal(
    <div
      ref={panelRef}
      role="dialog"
      aria-label={t("Queue")}
      className="fixed left-3 md:left-[4.5rem] xl:left-[13.5rem] bottom-4 z-[70] max-h-[calc(100dvh-4rem)] w-96 max-w-[calc(100vw-2rem)] md:max-w-[calc(100vw-5.5rem)] rf-panel rounded-xl border border-[var(--rf-border-strong)] shadow-2xl flex flex-col overflow-hidden"
    >
      <div className="px-3.5 py-2.5 border-b border-[var(--rf-border)] bg-[var(--rf-bg-elevated)] flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-semibold">
          <Sparkles className="w-3.5 h-3.5 text-[var(--rf-accent)]" />
          <span>{t("Queue")}</span>
          {queue.length > 0 && (
            <span className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)] text-[0.6875rem] font-medium">
              {queue.length}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label={t("Close")}
          title={t("Close")}
          className="p-1 rounded hover:bg-[var(--rf-bg-hover)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] cursor-pointer"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>
      <div className="min-h-0 overflow-y-auto divide-y divide-[var(--rf-border)]">
        {queue.length === 0 && (
          <p className="p-4 text-xs text-[var(--rf-text-muted)]">{t("Nothing is running.")}</p>
        )}
        {queue.map((job) => {
          const running = job.status === "running";
          const percent = job.progress != null ? Math.round(job.progress * 100) : null;
          return (
            <div key={job.job_id} className="p-3 space-y-2 text-xs">
              {running && job.preview_url && (
                <img
                  src={mediaUrl(job.preview_url)}
                  alt={t("Preview")}
                  className="w-full max-h-52 object-contain rounded-lg bg-[var(--rf-bg-input)]"
                />
              )}
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium truncate" title={job.checkpoint}>
                  {modelName(job.checkpoint) || t("Generating")}
                </span>
                <span className="text-[var(--rf-accent)] shrink-0 flex items-center gap-1">
                  {running && percent === null && <Loader2 className="w-3 h-3 animate-spin" />}
                  {running
                    ? percent !== null && `${percent}%`
                    : t(job.status === "paused" ? "Paused" : "Queued")}
                </span>
              </div>
              {running && (
                <div className="w-full h-1.5 rounded-full bg-[var(--rf-bg-input)] overflow-hidden">
                  <div
                    className="h-full bg-[var(--rf-accent)] transition-all duration-200"
                    style={{ width: `${Math.max(percent ?? 0, 3)}%` }}
                  />
                </div>
              )}
              <div className="text-[0.6875rem] text-[var(--rf-text-muted)]">
                {[
                  running && job.status_text,
                  job.width > 0 && job.height > 0 && `${job.width} × ${job.height}`,
                  job.origin === "api" && t("Started by another program"),
                ]
                  .filter(Boolean)
                  .join(" · ")}
              </div>
              {job.prompt && (
                <p className="line-clamp-2 text-[var(--rf-text-dim)]" title={job.prompt}>
                  {job.prompt}
                </p>
              )}
              <div className="flex gap-2">
                {/* No page shows another program's job: this panel is its place. */}
                {(job.origin === "create" || job.origin === "editor") && (
                  <button
                    type="button"
                    onClick={() => {
                      onOpenJob(job);
                      onClose();
                    }}
                    className="rf-btn-secondary px-2.5 py-1 flex items-center gap-1 cursor-pointer"
                  >
                    <ArrowRight className="w-3 h-3" />
                    {t("Open")}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() =>
                    void cancelJob(job.job_id).catch((err) =>
                      pushToast("error", err instanceof Error ? err.message : t("Cancel failed.")),
                    )
                  }
                  className="rf-btn-secondary px-2.5 py-1 flex items-center gap-1 cursor-pointer"
                >
                  <Square className="w-3 h-3" />
                  {t(running ? "Stop" : "Cancel")}
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>,
    document.body,
  );
};
