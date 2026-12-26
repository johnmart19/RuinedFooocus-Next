import { useEffect, useState } from "react";
import { apiFetch } from "@/api/client";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

interface Advice {
  state: "ready" | "loading" | "none";
  source?: string;
  known: string[];
  asked: Array<{ name: string; level: "known" | "little" | "none" }>;
  better: Array<{ template: string; title: string; model: string }>;
}

/** Which styles the chosen music model knows, by what its makers publish, and a note when the
 * description names one it hardly knows. */
export function MusicStyles({
  checkpoint,
  text,
  onAdd,
  onModel,
}: {
  checkpoint: string;
  text: string;
  /** Puts a style into the description. */
  onAdd: (style: string) => void;
  onModel: (checkpoint: string) => void;
}) {
  const { t } = useI18n();
  const installed = useAppStore((s) => s.bootstrap?.checkpoints);
  const openModels = useAppStore((s) => s.openModels);
  const [advice, setAdvice] = useState<Advice | null>(null);
  const [round, setRound] = useState(0);

  useEffect(() => {
    const request = new AbortController();
    // While typing only the last text is asked for.
    const timer = setTimeout(() => {
      const query = new URLSearchParams({ checkpoint, text: text.slice(0, 2000) });
      apiFetch<Advice>(`/api/v1/models/music-styles?${query}`, { signal: request.signal })
        .then((next) => {
          setAdvice(next);
          // The first look at a model reads its makers' pages: some seconds.
          if (next.state === "loading" && round < 8) setTimeout(() => setRound(round + 1), 4000);
        })
        .catch(() => {
          // Only a help: the page works without it.
          if (!request.signal.aborted) setAdvice(null);
        });
    }, 500);
    return () => {
      clearTimeout(timer);
      request.abort();
    };
  }, [checkpoint, text, round]);

  if (!advice || advice.state !== "ready") return null;
  const isHere = (model: string) =>
    Boolean(installed?.some((one) => one.value === model && one.installed));
  // Those on this PC first.
  const better = [...advice.better].sort((a, b) => +isHere(b.model) - +isHere(a.model));
  const weak = advice.asked.filter((one) => one.level !== "known").map((one) => one.name);

  return (
    <div className="space-y-2">
      {weak.length > 0 && (
        <div
          role="status"
          className="space-y-1.5 rounded-lg border border-[var(--rf-border)] bg-[var(--rf-bg-input)] p-2 text-xs"
        >
          <p>{t("This model hardly knows: {styles}.", { styles: weak.join(", ") })}</p>
          {better.length > 0 ? (
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <span className="text-[var(--rf-text-muted)]">{t("These models know it:")}</span>
              {better.map((one) => {
                const here = isHere(one.model);
                return (
                  <button
                    key={one.template}
                    type="button"
                    onClick={() => (here ? onModel(one.model) : openModels("audio", true))}
                    className="cursor-pointer text-[var(--rf-accent-text)] hover:underline"
                  >
                    {one.title.replace(/:.*$/, "")}
                    {!here && ` (${t("Download")})`}
                  </button>
                );
              })}
            </div>
          ) : (
            <p className="text-[var(--rf-text-muted)]">
              {t("Describe how it sounds: tempo, drums, bass, instruments and voice.")}
            </p>
          )}
        </div>
      )}
      <CollapsibleSection
        title={t("Styles this model knows")}
        subtitle={String(advice.known.length)}
      >
        <p className="rf-hint">{t("A click adds a style. The best known come first.")}</p>
        <div className="flex max-h-48 flex-wrap gap-1 overflow-y-auto">
          {advice.known.map((style) => (
            <button
              key={style}
              type="button"
              onClick={() => onAdd(style)}
              className="rf-btn-secondary cursor-pointer rounded-full px-2 py-0.5 text-xs"
            >
              {style}
            </button>
          ))}
        </div>
        {advice.source && (
          <a
            href={advice.source}
            target="_blank"
            rel="noreferrer"
            className="text-xs text-[var(--rf-accent-text)] hover:underline"
          >
            {t("From the makers' page")}
          </a>
        )}
      </CollapsibleSection>
    </div>
  );
}
