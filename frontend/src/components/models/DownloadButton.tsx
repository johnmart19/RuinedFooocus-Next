import type { ReactNode } from "react";
import { Download, Loader2, Pause } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import { runningDownload } from "@/lib/runningDownload";
import { useAppStore } from "@/stores/useAppStore";

/** A model's Download button. While one of its files is on its way it says so, and opens
 * the list of downloads, where it can be paused or stopped. */
export function DownloadButton({
  files,
  onDownload,
  main = false,
  title,
  children,
}: {
  /** The file names it downloads. */
  files: string[];
  onDownload: () => void;
  /** The main action of a details panel. */
  main?: boolean;
  title?: string;
  /** What it says when it is not "Download". */
  children?: ReactNode;
}) {
  const { t } = useI18n();
  const setDownloadsOpen = useAppStore((s) => s.setDownloadsOpen);
  const running = useAppStore((s) => runningDownload(Object.values(s.downloads), files));
  const Icon = running === "paused" ? Pause : running ? Loader2 : Download;
  return (
    <button
      type="button"
      title={running ? t("Downloads") : title}
      onClick={running ? () => setDownloadsOpen(true) : onDownload}
      className={`flex min-w-0 flex-1 cursor-pointer items-center justify-center gap-1.5 px-2 ${
        main ? "min-h-10 text-sm" : "min-h-8 w-full text-xs"
      } ${main && !running ? "rf-btn-primary" : "rf-btn-secondary"}`}
    >
      <Icon
        className={`shrink-0 ${main ? "h-4 w-4" : "h-3.5 w-3.5"} ${
          running === "downloading" ? "animate-spin" : ""
        }`}
      />
      <span className="truncate">
        {running === "paused"
          ? t("Paused")
          : running
            ? t("Downloading...")
            : children || t("Download")}
      </span>
    </button>
  );
}
