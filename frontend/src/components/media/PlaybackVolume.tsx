import { useSyncExternalStore } from "react";
import { Volume1, Volume2, VolumeX } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import { changeVolume, playbackVolume, subscribeVolume } from "@/lib/playbackVolume";

export function PlaybackVolume() {
  const { t } = useI18n();
  const { level, muted } = useSyncExternalStore(subscribeVolume, playbackVolume);
  const value = muted ? 0 : level;
  const Icon = muted ? VolumeX : level < 50 ? Volume1 : Volume2;
  const action = muted ? t("Unmute") : t("Mute");
  return (
    <div className="inline-flex items-center gap-1.5 text-xs">
      <button
        type="button"
        title={action}
        aria-label={action}
        onClick={() => changeVolume(muted ? level : 0)}
        className="rf-btn-secondary grid size-8 place-items-center"
      >
        <Icon className="size-4" />
      </button>
      <input
        aria-label={t("Volume")}
        title={t("Volume")}
        aria-valuetext={value + "%"}
        type="range"
        min={0}
        max={100}
        value={value}
        onChange={(event) => changeVolume(event.currentTarget.valueAsNumber)}
        className="w-20 cursor-pointer accent-[var(--rf-accent)]"
      />
      <span className="w-9 text-right tabular-nums">{value}%</span>
    </div>
  );
}
