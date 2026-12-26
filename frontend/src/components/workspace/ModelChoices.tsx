import { Download } from "lucide-react";
import { useEffect, useState } from "react";
import { apiFetch } from "@/api/client";
import { FitBadge } from "@/components/models/ModelCard";
import { useNeeds } from "@/components/models/useNeeds";
import { useI18n } from "@/i18n/useI18n";
import { firstChoices, type Choice } from "@/lib/modelChoices";
import { useAppStore } from "@/stores/useAppStore";

/** A page without a model: a few that make this kind of thing, those the graphics card holds
 * first, each with its download and the memory it needs. */
export function ModelChoices({ media }: { media: string }) {
  const { t } = useI18n();
  const needs = useNeeds();
  const pushToast = useAppStore((s) => s.pushToast);
  const setDownloadsOpen = useAppStore((s) => s.setDownloadsOpen);
  const artworkTick = useAppStore((s) => s.artworkTick);
  const [started, setStarted] = useState<string | null>(null);
  const [data, setData] = useState<{ items: Choice[]; gpu_vram_bytes: number | null } | null>(null);

  useEffect(() => {
    const request = new AbortController();
    apiFetch<{ items: Choice[]; gpu_vram_bytes: number | null }>(
      `/api/v1/models/tasks?media=${media}`,
      { signal: request.signal },
    )
      .then(setData)
      .catch(() => {}); // Only an offer: the Models page has them all.
    return () => request.abort();
  }, [media, artworkTick]);

  const choices = data ? firstChoices(data.items, data.gpu_vram_bytes) : [];
  if (!choices.length) return null;

  const download = async (choice: Choice) => {
    setStarted(choice.template);
    try {
      await apiFetch("/api/v1/models/tasks/download", {
        method: "POST",
        body: JSON.stringify({ template: choice.template }),
      });
      setDownloadsOpen(true);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Download failed to start."));
    } finally {
      setStarted(null); // A failed or cancelled download can be started again.
    }
  };

  return (
    <ul className="mx-auto w-full max-w-xl space-y-2">
      {choices.map((choice) => (
        <li
          key={choice.template}
          className="rf-panel flex flex-wrap items-center justify-between gap-2 rounded-xl p-3"
        >
          <div className="min-w-0 flex-1 basis-52">
            <div className="text-sm font-medium">{t(choice.title)}</div>
            <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-[var(--rf-text-muted)]">
              <span>{needs(choice.missing_bytes, choice.vram_bytes)}</span>
              <FitBadge fits={choice.fits} />
              {choice.page && (
                <a
                  href={choice.page}
                  target="_blank"
                  rel="noreferrer"
                  className="text-[var(--rf-accent-text)] hover:underline"
                >
                  {t("Page and licence")}
                </a>
              )}
            </div>
          </div>
          <button
            type="button"
            disabled={started !== null}
            onClick={() => void download(choice)}
            className="rf-btn-secondary inline-flex min-h-9 cursor-pointer items-center gap-1.5 px-3 text-xs"
          >
            <Download className="h-3.5 w-3.5" />
            {t("Download")}
          </button>
        </li>
      ))}
    </ul>
  );
}
