import type { DownloadItem } from "@/api/types";

const baseName = (path: string) => path.split(/[\\/]/).pop()?.toLowerCase() ?? "";

/** Whether all of these files are on their way: "downloading" (also while they wait their
 * turn), "paused" when all that are left are, or null. A part that another model brings
 * along is not enough: the rest still has to be asked for. */
export function runningDownload(
  downloads: Array<Pick<DownloadItem, "filename" | "status">>,
  files: string[],
): "downloading" | "paused" | null {
  const states = files.map((file) =>
    downloads.filter((item) => baseName(item.filename) === baseName(file)).map((it) => it.status),
  );
  const has = (status: DownloadItem["status"]) => states.some((all) => all.includes(status));
  const coming = states.every((all) =>
    all.some((status) => ["downloading", "paused", "completed"].includes(status)),
  );
  if (!coming) return null;
  return has("downloading") ? "downloading" : has("paused") ? "paused" : null;
}
