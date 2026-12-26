import React, { useRef } from "react";
import { createPortal } from "react-dom";
import {
  ArrowRight,
  AudioLines,
  Box,
  Film,
  Image as ImageIcon,
  Loader2,
  Music,
  Sparkles,
  Square,
  X,
} from "lucide-react";
import { mediaUrl } from "@/api/client";
import type { GenerationJob } from "@/api/types";
import { IconButton } from "@/components/ui/IconButton";
import { useDismiss } from "@/hooks/useDismiss";
import { usePopoverPlace } from "@/hooks/usePopoverPlace";
import { useI18n } from "@/i18n/useI18n";
import { queueOrder } from "@/lib/jobs";
import { jobKind, modelLabel } from "@/lib/modelLabels";
import { cancelJob } from "@/lib/stopJob";
import { useAppStore } from "@/stores/useAppStore";

const ICONS = { image: ImageIcon, video: Film, music: Music, speech: AudioLines, "3d": Box };

/** What RF is working on and what waits, whichever page or program started it: model,
 * size, step, live preview, and Stop. */
export const JobsPopover: React.FC<{
  open: boolean;
  onClose: () => void;
  onOpenJob: (job: GenerationJob) => void;
}> = ({ open, onClose, onOpenJob }) => {
  const { t } = useI18n();
  const jobs = useAppStore((s) => s.jobs);
  const listed = useAppStore((s) => s.bootstrap?.checkpoints);
  const pushToast = useAppStore((s) => s.pushToast);
  const panelRef = useRef<HTMLDivElement>(null);

  const place = usePopoverPlace(open, panelRef, "[data-jobs-trigger]");
  useDismiss(open, panelRef, onClose, "[data-jobs-trigger]");

  if (!open) return null;
  const queue = queueOrder(jobs);

  return createPortal(
    <div
      ref={panelRef}
      role="dialog"
      aria-label={t("Queue")}
      style={place}
      className="fixed z-[70] w-96 max-w-[calc(100vw-1rem)] rf-panel rounded-xl border border-[var(--rf-border-strong)] shadow-2xl flex flex-col overflow-hidden"
    >
      <div className="px-3.5 py-2.5 border-b border-[var(--rf-border)] bg-[var(--rf-bg-elevated)] flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 rf-heading">
          <Sparkles className="w-3.5 h-3.5 text-[var(--rf-accent-text)]" />
          <span>{t("Queue")}</span>
          {queue.length > 0 && <span className="rf-badge">{queue.length}</span>}
        </div>
        <IconButton icon={X} label={t("Close")} onClick={onClose} />
      </div>
      <div className="min-h-0 overflow-y-auto divide-y divide-[var(--rf-border)]">
        {queue.length === 0 && (
          <p className="p-4 text-xs text-[var(--rf-text-muted)]">{t("Nothing is running.")}</p>
        )}
        {queue.map((job) => {
          const running = job.status === "running";
          const Icon = ICONS[jobKind(job.checkpoint, listed)];
          const percent = job.progress != null ? Math.round(job.progress * 100) : null;
          return (
            <div key={job.job_id} className="p-3 space-y-2 text-[0.8125rem]">
              {running && job.preview_url && (
                <img
                  src={mediaUrl(job.preview_url)}
                  alt={t("Preview")}
                  className="w-full max-h-52 object-contain rounded-lg bg-[var(--rf-bg-input)]"
                />
              )}
              <div className="flex items-center justify-between gap-2">
                <span className="flex min-w-0 items-center gap-1.5 font-medium">
                  <Icon aria-hidden className="h-3.5 w-3.5 shrink-0 text-[var(--rf-accent-text)]" />
                  <span className="truncate" title={job.checkpoint}>
                    {modelLabel(job.checkpoint, listed) || t("Generating")}
                  </span>
                </span>
                <span className="text-[var(--rf-accent-text)] shrink-0 flex items-center gap-1">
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
              <div className="text-xs text-[var(--rf-text-muted)]">
                {[
                  running && t(job.status_text),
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
