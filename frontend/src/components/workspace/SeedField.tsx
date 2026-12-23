import { Dices, RotateCcw } from "lucide-react";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import type { WorkspaceDraft } from "@/lib/workspaceCapabilities";

/** The seed: random, or a number that repeats a result. */
export function SeedField({
  seed,
  random,
  lastSeed,
  onChange,
}: {
  seed: number;
  random: boolean;
  /** The seed of the last finished result, to use again. */
  lastSeed: number | null;
  onChange: (patch: Partial<Pick<WorkspaceDraft, "seed" | "randomSeed">>) => void;
}) {
  const { t } = useI18n();
  return (
    <div className="min-w-0 space-y-1.5">
      <span
        className="rf-label block"
        title={t("Repeats a result: the same seed and settings give the same output.")}
      >
        {t("Seed")}
      </span>
      <div className="flex items-center gap-1">
        {/* A random seed shows "Random", not a stale number that reads as the next one. */}
        <input
          type="number"
          aria-label={t("Seed")}
          value={random ? "" : seed}
          placeholder={random ? t("Random") : undefined}
          disabled={random}
          onChange={(e) => onChange({ seed: Number(e.target.value) })}
          className="rf-input h-8 w-full min-w-0 px-2.5 text-[0.8125rem] tabular-nums"
        />
        <IconButton
          icon={Dices}
          label={t("Random seed")}
          aria-pressed={random}
          onClick={() => onChange({ randomSeed: !random })}
        />
        {lastSeed !== null && Number.isFinite(lastSeed) && (
          <IconButton
            icon={RotateCcw}
            label={t("Reuse last seed")}
            onClick={() => onChange({ seed: lastSeed, randomSeed: false })}
          />
        )}
      </div>
    </div>
  );
}
