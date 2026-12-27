import { useEffect, useState } from "react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** Says that notes such as "(bass solo, 20 s)" in the lyrics may be sung, and offers to move
 * them to the description. The lyrics change only on the click. */
export function LyricsNotes({
  checkpoint,
  lyrics,
  onMove,
}: {
  checkpoint: string;
  lyrics: string;
  onMove: (lyrics: string, notes: string[]) => void;
}) {
  const { t } = useI18n();
  const guest = useAppStore((s) => Boolean(s.bootstrap?.health?.guest));
  const [found, setFound] = useState<{ of: string; text: string; notes: string[] } | null>(null);
  // Notes stand in brackets: other lyrics need no question.
  const asks = !guest && /[[(（]/.test(lyrics);

  useEffect(() => {
    if (!asks) return;
    const request = new AbortController();
    const timer = setTimeout(() => {
      apiFetch<{ text: string; notes: string[] }>("/api/v1/prompting/song", {
        method: "POST",
        body: JSON.stringify({ part: "notes", checkpoint, lyrics }),
        signal: request.signal,
      })
        .then((next) => setFound({ of: lyrics, ...next }))
        .catch(() => {}); // Only a help.
    }, 600);
    return () => {
      clearTimeout(timer);
      request.abort();
    };
  }, [asks, checkpoint, lyrics]);

  if (!asks || !found || found.of !== lyrics || !found.notes.length) return null;
  return (
    <div
      role="status"
      className="space-y-1 rounded-lg border border-[var(--rf-border)] bg-[var(--rf-bg-input)] p-2 text-xs"
    >
      <p>
        {t("This model may sing these notes: {notes}.", {
          notes: found.notes.slice(0, 4).join("; ") + (found.notes.length > 4 ? "…" : ""),
        })}
      </p>
      <button
        type="button"
        onClick={() => onMove(found.text, found.notes)}
        className="cursor-pointer text-[var(--rf-accent-text)] hover:underline"
      >
        {t("Move them to the description")}
      </button>
    </div>
  );
}
