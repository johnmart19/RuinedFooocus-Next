import React, { useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import { Download, Pause, Play, RotateCcw, Square, X } from "lucide-react";
import type { DownloadItem } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

interface DownloadsPopoverProps {
  open: boolean;
  onClose: () => void;
}

function formatByteSize(bytes: number | null | undefined): string {
  if (!bytes || bytes <= 0) return "0 B";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KiB`;
  return `${bytes} B`;
}

function sortDownloads(items: DownloadItem[]): DownloadItem[] {
  const rank = (status: DownloadItem["status"]) =>
    status === "downloading" ? 0 : status === "paused" ? 2 : 3;
  const order = (item: DownloadItem) =>
    item.status === "downloading" && item.queued ? 1 : rank(item.status);
  return [...items].sort((a, b) => order(a) - order(b));
}

export const DownloadsPopover: React.FC<DownloadsPopoverProps> = ({ open, onClose }) => {
  const { t } = useI18n();
  const downloads = useAppStore((s) => s.downloads);
  const pauseDownload = useAppStore((s) => s.pauseDownload);
  const resumeDownload = useAppStore((s) => s.resumeDownload);
  const cancelDownload = useAppStore((s) => s.cancelDownload);
  const retryDownload = useAppStore((s) => s.retryDownload);
  const dismissDownload = useAppStore((s) => s.dismissDownload);
  const clearFinishedDownloads = useAppStore((s) => s.clearFinishedDownloads);

  const panelRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onMouseDown = (event: MouseEvent) => {
      const target = event.target as Node | null;
      if (panelRef.current?.contains(target)) return;
      if (target instanceof Element && target.closest("[data-downloads-trigger]")) return;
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

  const items = sortDownloads(Object.values(downloads));
  const finishedCount = items.filter(
    (d) => d.status === "completed" || d.status === "failed" || d.status === "cancelled",
  ).length;

  return createPortal(
    <div
      ref={panelRef}
      role="dialog"
      aria-label={t("Downloads")}
      className="fixed left-3 md:left-[4.5rem] xl:left-[13.5rem] top-[max(3rem,env(safe-area-inset-top))] z-[70] max-h-[calc(100dvh-4rem)] w-96 max-w-[calc(100vw-2rem)] md:max-w-[calc(100vw-5.5rem)] rf-panel rounded-xl border border-[var(--rf-border-strong)] shadow-2xl flex flex-col overflow-hidden"
    >
      <div className="px-3.5 py-2.5 border-b border-[var(--rf-border)] bg-[var(--rf-bg-elevated)] flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-semibold">
          <Download className="w-3.5 h-3.5 text-[var(--rf-accent)]" />
          <span>{t("Downloads")}</span>
          {items.length > 0 && (
            <span className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)] text-[0.6875rem] font-medium">
              {items.length}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          {finishedCount > 0 && (
            <button
              type="button"
              onClick={clearFinishedDownloads}
              className="text-[0.6875rem] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] cursor-pointer"
            >
              {t("Clear finished")}
            </button>
          )}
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
      </div>

      <div className="min-h-0 max-h-96 overflow-y-auto divide-y divide-[var(--rf-border)]">
        {items.length === 0 ? (
          <div className="px-4 py-6 text-center text-xs text-[var(--rf-text-dim)]">
            {t("No active downloads.")}
          </div>
        ) : (
          items.map((dl) => {
            const active = dl.status === "downloading" || dl.status === "paused";
            const pct = Math.min(100, Math.max(0, Math.round((dl.progress || 0) * 100)));
            const speedMbps = (dl.bytes_per_sec / (1024 * 1024)).toFixed(1);
            // A part shows the downloads it belongs to: stopping them stops it too.
            const owners = (dl.parents || [])
              .map((owner) => downloads[owner]?.filename)
              .filter(Boolean);
            return (
              <div key={dl.id} className="px-3.5 py-2.5 space-y-1.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="font-medium truncate min-w-0"
                    title={dl.destination || dl.filename}
                  >
                    {dl.filename}
                  </span>
                  <div className="flex items-center gap-1 shrink-0">
                    {dl.status === "downloading" && (
                      <>
                        {dl.can_pause !== false && (
                          <button
                            type="button"
                            onClick={() => void pauseDownload(dl.id)}
                            aria-label={t("Pause")}
                            title={t("Pause")}
                            className="p-1 rounded hover:bg-[var(--rf-bg-hover)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] cursor-pointer"
                          >
                            <Pause className="w-3.5 h-3.5" />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => void cancelDownload(dl.id)}
                          aria-label={t("Stop")}
                          title={t("Stop")}
                          className="p-1 rounded hover:bg-[var(--rf-danger)]/15 text-[var(--rf-text-muted)] hover:text-[var(--rf-danger)] cursor-pointer"
                        >
                          <Square className="w-3.5 h-3.5" />
                        </button>
                      </>
                    )}
                    {dl.status === "paused" && (
                      <>
                        <button
                          type="button"
                          onClick={() => void resumeDownload(dl.id)}
                          aria-label={t("Resume")}
                          title={t("Resume")}
                          className="p-1 rounded hover:bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] cursor-pointer"
                        >
                          <Play className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => void cancelDownload(dl.id)}
                          aria-label={t("Stop")}
                          title={t("Stop")}
                          className="p-1 rounded hover:bg-[var(--rf-danger)]/15 text-[var(--rf-text-muted)] hover:text-[var(--rf-danger)] cursor-pointer"
                        >
                          <Square className="w-3.5 h-3.5" />
                        </button>
                      </>
                    )}
                    {dl.status === "failed" && (
                      <button
                        type="button"
                        onClick={() => void retryDownload(dl.id)}
                        aria-label={t("Retry")}
                        title={t("Retry")}
                        className="p-1 rounded hover:bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] cursor-pointer"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                      </button>
                    )}
                    {!active && (
                      <button
                        type="button"
                        onClick={() => dismissDownload(dl.id)}
                        aria-label={t("Dismiss")}
                        title={t("Dismiss")}
                        className="p-1 rounded hover:bg-[var(--rf-bg-hover)] text-[var(--rf-text-dim)] hover:text-[var(--rf-text)] cursor-pointer"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                </div>

                {active && (
                  <div className="w-full h-1.5 rounded-full bg-[var(--rf-bg-input)] overflow-hidden">
                    <div
                      className={`h-full transition-all duration-150 ${
                        dl.status === "paused" ? "bg-amber-400/80" : "bg-[var(--rf-accent)]"
                      }`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                )}

                <div className="flex items-center justify-between gap-2 text-[0.6875rem] text-[var(--rf-text-muted)]">
                  <span className="font-mono truncate">
                    {dl.total_bytes > 0
                      ? `${formatByteSize(dl.received_bytes)} / ${formatByteSize(dl.total_bytes)}`
                      : dl.received_bytes > 0
                        ? formatByteSize(dl.received_bytes)
                        : ""}
                  </span>
                  <span className="shrink-0 font-mono">
                    {dl.status === "downloading" &&
                      (dl.queued ? t("Queued") : `${pct}% · ${speedMbps} MB/s`)}
                    {dl.status === "paused" &&
                      [
                        `${pct}%`,
                        dl.interrupted
                          ? t("Interrupted when the app closed: Resume continues it")
                          : t("Paused"),
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                    {dl.status === "completed" && (
                      <span className="text-emerald-400 font-sans font-medium">
                        {t("Completed")}
                      </span>
                    )}
                    {dl.status === "cancelled" && (
                      <span className="text-[var(--rf-text-dim)] font-sans font-medium">
                        {t("Cancelled")}
                      </span>
                    )}
                    {dl.status === "failed" && (
                      <span className="text-[var(--rf-danger)] font-sans font-medium">
                        {t("Failed")}
                      </span>
                    )}
                  </span>
                </div>
                {active && owners.length > 0 && (
                  <p className="text-[0.6875rem] text-[var(--rf-text-dim)] truncate">
                    {t("Part of {names}", { names: owners.join(", ") })}
                  </p>
                )}
                {dl.status === "failed" && dl.error && (
                  <p className="text-[0.6875rem] text-[var(--rf-danger)] break-words whitespace-pre-wrap">
                    {dl.error}
                  </p>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>,
    document.body,
  );
};
