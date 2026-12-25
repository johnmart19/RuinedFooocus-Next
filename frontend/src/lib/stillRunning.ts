import type { BootstrapPayload, DownloadItem, GenerationJob } from "../api/types.ts";
import { jobPlaceOf } from "./jobPlace.ts";
import { isActive, queueOrder } from "./jobs.ts";

const PLACES = { images: "Images", video: "Video", "3d": "3D", audio: "Audio" } as const;

/** What closing the app would end, one line each: jobs in their order, downloads that run,
 * and a chat reply being written. A paused download loses nothing. */
export function stillRunning(
  state: {
    jobs: Record<number, GenerationJob>;
    downloads: Record<string, DownloadItem>;
    chatReplying: boolean;
    bootstrap: BootstrapPayload | null;
  },
  t: (text: string) => string,
): Array<{ name: string; detail?: string }> {
  const share = (value: number | null) =>
    typeof value === "number" && value > 0 ? `${Math.min(99, Math.round(value * 100))}%` : "";
  const jobs = queueOrder(state.jobs)
    .filter(isActive)
    .map((job) => {
      const place = jobPlaceOf(job, state.bootstrap);
      const words = (job.prompt || "").replace(/\s+/g, " ").trim();
      const about = words.length > 60 ? `${words.slice(0, 57)}...` : words;
      return {
        name: [t(PLACES[place?.workspace ?? "images"]), about].filter(Boolean).join(": "),
        detail:
          job.status === "queued"
            ? t("Queued")
            : job.status === "paused"
              ? t("Paused")
              : share(job.progress),
      };
    });
  const downloads = Object.values(state.downloads)
    .filter((item) => item.status === "downloading")
    .map((item) => ({
      name: `${t("Download")}: ${item.filename}`,
      detail: item.queued ? t("Queued") : share(item.progress),
    }));
  return [...(state.chatReplying ? [{ name: t("Chat reply") }] : []), ...jobs, ...downloads];
}
