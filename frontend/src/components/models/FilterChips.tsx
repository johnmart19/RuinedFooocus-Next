import { useState } from "react";
import { useI18n } from "@/i18n/useI18n";

export interface Chip {
  value: string;
  label: string;
  count?: number | null;
  title?: string;
}

const CHIP =
  "min-h-8 cursor-pointer rounded-full border px-3 text-xs transition-colors duration-150";

/** One choice among many, as a row of chips; the rare ones wait behind "More". */
export function FilterChips({
  label,
  value,
  chips,
  onChange,
  limit = Infinity,
}: {
  label: string;
  value: string;
  chips: Chip[];
  onChange: (value: string) => void;
  limit?: number;
}) {
  const { t } = useI18n();
  const [all, setAll] = useState(false);
  const short = chips.length > limit + 1 && !all;
  // A chosen chip stays in sight.
  const shown = short
    ? chips.filter((chip, index) => index < limit || chip.value === value)
    : chips;
  return (
    <div role="group" aria-label={label} className="flex flex-wrap gap-1.5">
      {shown.map((chip) => (
        <button
          key={chip.value}
          type="button"
          aria-pressed={value === chip.value}
          title={chip.title}
          onClick={() => onChange(chip.value)}
          className={`${CHIP} ${
            value === chip.value
              ? "border-transparent bg-[var(--rf-accent-soft)] font-medium text-[var(--rf-accent-text)]"
              : "border-[var(--rf-border-strong)] text-[var(--rf-text-muted)] hover:bg-[var(--rf-bg-hover)] hover:text-[var(--rf-text)]"
          }`}
        >
          {chip.label}
          {chip.count != null && <span className="ml-1.5 tabular-nums">{chip.count}</span>}
        </button>
      ))}
      {chips.length > limit + 1 && (
        <button
          type="button"
          aria-expanded={all}
          onClick={() => setAll(!all)}
          className={`${CHIP} border-transparent text-[var(--rf-text-muted)] hover:bg-[var(--rf-bg-hover)] hover:text-[var(--rf-text)]`}
        >
          {all ? t("Show fewer") : `${t("More")} (${chips.length - shown.length})`}
        </button>
      )}
    </div>
  );
}
