import { Radio, Square } from "lucide-react";
import { PlaybackVolume } from "./PlaybackVolume";
import { useI18n } from "@/i18n/useI18n";
import { streamPlayer, useStreamState } from "@/lib/streamPlayer";

/** The switch for models that can play while they generate. */
export function PlayWhileGenerating({
  checked,
  onChange,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
}) {
  const { t } = useI18n();
  return (
    <label className="flex items-start gap-2 text-xs cursor-pointer">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="mt-0.5"
      />
      <span>
        <span className="block">{t("Play while generating")}</span>
        <span className="rf-hint block">
          {t("Hear the speech as it is made; the full clip is saved when it finishes.")}
        </span>
      </span>
    </label>
  );
}

/** "Playing as it generates" with Stop, while a job's streamed speech plays. */
export function StreamingStatus({ jobId }: { jobId: number | null | undefined }) {
  const { t } = useI18n();
  const state = useStreamState();
  if (jobId == null || state.jobId !== jobId || !state.playing) return null;
  return (
    <div
      role="status"
      className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--rf-text-muted)]"
    >
      <span className="flex items-center gap-1.5">
        <Radio className="w-3.5 h-3.5 text-[var(--rf-accent-text)] animate-pulse" />
        {t("Playing as it generates")}
      </span>
      <PlaybackVolume />
      <button
        type="button"
        onClick={() => streamPlayer.stop(jobId)}
        className="rf-btn-secondary min-h-8 px-2.5 flex items-center gap-1.5 cursor-pointer"
      >
        <Square className="w-3 h-3" />
        {t("Stop playback")}
      </button>
    </div>
  );
}
