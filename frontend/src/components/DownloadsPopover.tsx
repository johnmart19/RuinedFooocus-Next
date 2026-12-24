import React, { useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import { createPortal } from "react-dom";
import { Download, Pause, Play, RotateCcw, Square, X } from "lucide-react";
import type { DownloadItem } from "@/api/types";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { placePopover } from "@/lib/placePopover";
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
  const [place, setPlace] = useState<CSSProperties>({ visibility: "hidden" });

  // It opens at the button that was clicked: the sidebar's or the Models page's.
  useLayoutEffect(() => {
    if (!open) return;
    const triggers = [...document.querySelectorAll("[data-downloads-trigger]")].filter((el) =>
      el.checkVisibility(),
    );
    const button = triggers.find((el) => el === document.activeElement) ?? triggers[0];
    const put = () => {
      const width = panelRef.current?.offsetWidth ?? 0;
      const box = button?.isConnected
        ? button.getBoundingClientRect()
        : { left: 0, top: 0, right: 0, bottom: 40 };
      setPlace(placePopover(box, width, { width: window.innerWidth, height: window.innerHeight }));
    };
    put();
    window.addEventListener("resize", put);
    return () => window.removeEventListener("resize", put);
  }, [open]);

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
      style={place}
      className="fixed z-[70] w-96 max-w-[calc(100vw-1rem)] rf-panel rounded-xl border border-[var(--rf-border-strong)] shadow-2xl flex flex-col overflow-hidden"
    >
      <div className="px-3.5 py-2.5 border-b border-[var(--rf-border)] bg-[var(--rf-bg-elevated)] flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-semibold">
          <Download className="w-3.5 h-3.5 text-[var(--rf-accent-text)]" />
          <span>{t("Downloads")}</span>
          {items.length > 0 && (
            <span className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)] text-xs font-medium">
              {items.length}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          {finishedCount > 0 && (
            <button
              type="button"
              onClick={clearFinishedDownloads}
              className="text-xs text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] cursor-pointer"
            >
              {t("Clear finished")}
            </button>
          )}
          <IconButton icon={X} label={t("Close")} onClick={onClose} />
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
              <div key={dl.id} className="px-3.5 py-2.5 space-y-1.5 text-[0.8125rem]">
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
                          <IconButton
                            icon={Pause}
                            label={t("Pause")}
                            onClick={() => void pauseDownload(dl.id)}
                          />
                        )}
                        <IconButton
                          icon={Square}
                          label={t("Stop")}
                          onClick={() => void cancelDownload(dl.id)}
                        />
                      </>
                    )}
                    {dl.status === "paused" && (
                      <>
                        <IconButton
                          icon={Play}
                          label={t("Resume")}
                          onClick={() => void resumeDownload(dl.id)}
                        />
                        <IconButton
                          icon={Square}
                          label={t("Stop")}
                          onClick={() => void cancelDownload(dl.id)}
                        />
                      </>
                    )}
                    {dl.status === "failed" && (
                      <IconButton
                        icon={RotateCcw}
                        label={t("Retry")}
                        onClick={() => void retryDownload(dl.id)}
                      />
                    )}
                    {!active && (
                      <IconButton
                        icon={X}
                        label={t("Dismiss")}
                        onClick={() => dismissDownload(dl.id)}
                      />
                    )}
                  </div>
                </div>

                {active && (
                  <div className="w-full h-1.5 rounded-full bg-[var(--rf-bg-input)] overflow-hidden">
                    <div
                      className={`h-full transition-all duration-150 ${
                        dl.status === "paused" ? "bg-[var(--rf-warning)]" : "bg-[var(--rf-accent)]"
                      }`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                )}

                <div className="flex items-center justify-between gap-2 text-xs text-[var(--rf-text-muted)]">
                  <span className="tabular-nums truncate">
                    {dl.total_bytes > 0
                      ? `${formatByteSize(dl.received_bytes)} / ${formatByteSize(dl.total_bytes)}`
                      : dl.received_bytes > 0
                        ? formatByteSize(dl.received_bytes)
                        : ""}
                  </span>
                  <span className="shrink-0 tabular-nums">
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
                      <span className="text-[var(--rf-success)] font-medium">{t("Completed")}</span>
                    )}
                    {dl.status === "cancelled" && (
                      <span className="text-[var(--rf-text-dim)] font-medium">
                        {t("Cancelled")}
                      </span>
                    )}
                    {dl.status === "failed" && (
                      <span className="text-[var(--rf-danger)] font-medium">{t("Failed")}</span>
                    )}
                  </span>
                </div>
                {active && owners.length > 0 && (
                  <p className="text-xs text-[var(--rf-text-dim)] truncate">
                    {t("Part of {names}", { names: owners.join(", ") })}
                  </p>
                )}
                {dl.status === "failed" && dl.error && (
                  <p className="text-xs text-[var(--rf-danger)] break-words whitespace-pre-wrap">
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
