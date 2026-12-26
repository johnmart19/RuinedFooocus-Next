import { Download, Loader2 } from "lucide-react";
import { useEffect, useState } from "react";
import { apiFetch } from "@/api/client";
import { FitBadge } from "@/components/models/ModelCard";
import { Badge } from "@/components/ui/Badge";
import { useNeeds } from "@/components/models/useNeeds";
import { useI18n } from "@/i18n/useI18n";
import { betterChoice, describeChoice, firstChoices, type Choice } from "@/lib/modelChoices";
import { useAppStore } from "@/stores/useAppStore";

/** A page without a model: a few that make this kind of thing, those the graphics card holds
 * first, each with its download and the memory it needs. ``better``: a page with models, and
 * the suggested one is not among them; nothing shows when there is none. */
export function ModelChoices({ media, better = false }: { media: string; better?: boolean }) {
  const { t } = useI18n();
  const needs = useNeeds();
  const pushToast = useAppStore((s) => s.pushToast);
  const setDownloadsOpen = useAppStore((s) => s.setDownloadsOpen);
  const artworkTick = useAppStore((s) => s.artworkTick);
  const offline = useAppStore((s) => Boolean(s.bootstrap?.health?.offline));
  const [started, setStarted] = useState<string | null>(null);
  const [waitedLong, setWaitedLong] = useState(false);
  const [data, setData] = useState<{ items: Choice[]; gpu_vram_bytes: number | null } | null>(null);

  useEffect(() => {
    const request = new AbortController();
    apiFetch<{ items: Choice[]; gpu_vram_bytes: number | null }>(
      `/api/v1/models/tasks?media=${media}`,
      { signal: request.signal },
    )
      .then(setData)
      .catch(() => {
        // Only an offer: the Models page has them all.
        if (!request.signal.aborted) setData({ items: [], gpu_vram_bytes: null });
      });
    return () => request.abort();
  }, [media, artworkTick]);

  const suggested = better && data ? betterChoice(data.items, data.gpu_vram_bytes) : undefined;
  const choices = suggested
    ? [suggested]
    : data
      ? firstChoices(data.items, data.gpu_vram_bytes)
      : [];
  // The sizes are looked up at first use; an event brings them.
  const waiting = !data || (!offline && !choices.length && data.items.some((i) => i.can_create));
  useEffect(() => {
    if (!waiting) return;
    const timer = window.setTimeout(() => setWaitedLong(true), 60_000);
    return () => window.clearTimeout(timer);
  }, [waiting]);

  if (better && !suggested) return null;
  if (waiting)
    return (
      <p role="status" className="rf-hint flex items-center justify-center gap-1.5">
        {!waitedLong && <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />}
        {waitedLong
          ? t("The sizes could not be looked up. All models has the full list.")
          : t("Looking for models that suit this PC. The first time takes a little longer…")}
      </p>
    );
  if (!choices.length) return null;

  const download = async (choice: Choice & { purpose?: string }) => {
    setStarted(choice.template);
    try {
      const { purpose, template } = choice;
      await apiFetch(`/api/v1/models/${purpose ? "starters" : "tasks"}/download`, {
        method: "POST",
        body: JSON.stringify(purpose ? { purpose, small: true } : { template }),
      });
      setDownloadsOpen(true);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Download failed to start."));
    } finally {
      setStarted(null); // A failed or cancelled download can be started again.
    }
  };

  const list = (
    <ul className="mx-auto w-full max-w-xl space-y-2">
      {choices.map((choice, index) => (
        <li
          key={choice.template}
          className="rf-panel flex flex-wrap items-center justify-between gap-2 rounded-xl p-3"
        >
          <div className="min-w-0 flex-1 basis-52">
            <div className="text-sm font-medium">
              {t(choice.title)}
              {choice.purpose && ` (${t("Small")})`}
            </div>
            <p className="rf-hint mt-0.5 empty:hidden">{describeChoice(choice, t)}</p>
            <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-[var(--rf-text-muted)]">
              <span>{needs(choice.missing_bytes, choice.vram_bytes)}</span>
              {choice.suggested && choice.fits && <Badge tone="accent">{t("Suggested")}</Badge>}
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
            className={`${
              index === 0 && !better && choice.fits ? "rf-btn-primary" : "rf-btn-secondary"
            } inline-flex min-h-9 cursor-pointer items-center gap-1.5 px-3 text-xs`}
          >
            <Download className="h-3.5 w-3.5" />
            {t("Download")}
          </button>
        </li>
      ))}
    </ul>
  );
  if (!better) return list;
  return (
    <div className="space-y-2">
      <p className="rf-hint text-center">{t("This model gives better results:")}</p>
      {list}
    </div>
  );
}
