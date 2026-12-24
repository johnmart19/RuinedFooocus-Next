import type { CSSProperties } from "react";
import { useI18n } from "@/i18n/useI18n";
import { languageLabel } from "@/lib/languages";
import { useAppStore } from "@/stores/useAppStore";

interface Timed {
  start?: number;
  end?: number;
  text?: string;
  word?: string;
  speaker_id?: string | number;
  speaker?: string | number;
}

export interface TimedDetails {
  words?: Timed[];
  segments?: Timed[];
  speaker_turns?: Timed[];
  language?: string;
}

/** One theme color per speaker; the name beside it says who it is. */
const COLORS = [
  "var(--rf-accent-text)",
  "var(--rf-success)",
  "var(--rf-warning)",
  "var(--rf-danger)",
  "var(--rf-text)",
];

function stamp(value?: number) {
  const total = Math.max(0, Number(value || 0));
  const minutes = Math.floor(total / 60);
  return `${minutes}:${(total - minutes * 60).toFixed(2).padStart(5, "0")}`;
}

/**
 * A transcript or analysis with its timings: one row per speaker turn, segment
 * or (when nothing coarser came back) word, with the time range and, for
 * diarization, the speaker in a colour of its own.
 */
export function TimedResult({
  text,
  details,
  onSeek,
}: {
  text: string;
  details?: TimedDetails | null;
  /** Jump the recording to a row's start (rows become buttons). */
  onSeek?: (seconds: number) => void;
}) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const rows =
    (details?.speaker_turns?.length && details.speaker_turns) ||
    (details?.segments?.length && details.segments) ||
    (details?.words?.length && details.words) ||
    null;
  const firstLine = text.split("\n\n")[0].trim();
  if (!rows) {
    return (
      <pre className="rf-input p-2.5 text-xs whitespace-pre-wrap break-words font-sans">{text}</pre>
    );
  }
  const speakers = [
    ...new Set(rows.map((row) => String(row.speaker_id ?? row.speaker ?? ""))),
  ].filter(Boolean);
  const color = (who: string) => COLORS[speakers.indexOf(who) % COLORS.length];
  return (
    <div className="space-y-2">
      {firstLine && !firstLine.startsWith("[") && (
        <p className="rf-input p-2.5 text-xs whitespace-pre-wrap break-words">{firstLine}</p>
      )}
      {details?.language && (
        <div className="text-xs text-[var(--rf-text-dim)]">
          {t("Language")}: {languageLabel(details.language, locale)}
        </div>
      )}
      <ol
        className="rf-input p-1.5 max-h-80 overflow-y-auto text-xs space-y-0.5"
        aria-label={t("Timings")}
      >
        {rows.map((row, index) => {
          const who = String(row.speaker_id ?? row.speaker ?? "");
          return (
            <li
              key={index}
              className="flex items-baseline gap-2 px-1 py-0.5 rounded hover:bg-[var(--rf-bg-hover)]"
            >
              {onSeek && row.start !== undefined ? (
                <button
                  type="button"
                  onClick={() => onSeek(Number(row.start))}
                  title={t("Play from here")}
                  className="min-h-6 shrink-0 cursor-pointer font-mono text-xs text-[var(--rf-accent-text)] tabular-nums hover:underline"
                >
                  {stamp(row.start)}–{stamp(row.end)}
                </button>
              ) : (
                <span className="font-mono text-xs text-[var(--rf-text-dim)] shrink-0 tabular-nums">
                  {stamp(row.start)}–{stamp(row.end)}
                </span>
              )}
              {who && (
                <span
                  className="rf-badge shrink-0"
                  style={{ "--tone": color(who) } as CSSProperties}
                >
                  {t("Speaker {name}", { name: who })}
                </span>
              )}
              <span className="min-w-0 break-words">{(row.text ?? row.word ?? "").trim()}</span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
