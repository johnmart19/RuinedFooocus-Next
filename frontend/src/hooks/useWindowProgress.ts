import { useEffect, useMemo } from "react";
import { isTauri } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { isActive, latestJob } from "@/lib/jobs";
import { windowProgress } from "@/lib/windowProgress";
import { useAppStore } from "@/stores/useAppStore";

/** Mirror the running job on the taskbar button and in the window title. */
export function useWindowProgress() {
  const { t } = useI18n();
  const jobs = useAppStore((s) => s.jobs);
  const job = useMemo(() => latestJob(jobs, isActive), [jobs]);
  const state = windowProgress(job, { paused: t("Paused"), queued: t("Queued") });
  const { status, progress, title } = state;

  useEffect(() => {
    document.title = title;
    if (!isTauri()) return;
    void (async () => {
      try {
        const { getCurrentWindow, ProgressBarStatus } = await import("@tauri-apps/api/window");
        const win = getCurrentWindow();
        const map = {
          none: ProgressBarStatus.None,
          normal: ProgressBarStatus.Normal,
          indeterminate: ProgressBarStatus.Indeterminate,
          paused: ProgressBarStatus.Paused,
        } as const;
        await win.setProgressBar({ status: map[status], progress });
        await win.setTitle(title);
      } catch {
        // A convenience: never let it break the page.
      }
    })();
  }, [status, progress, title]);
}
