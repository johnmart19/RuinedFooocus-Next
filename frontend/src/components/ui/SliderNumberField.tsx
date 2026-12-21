import React from "react";
import { RotateCcw } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";

const MAX_SLIDER_SPAN = 100000;

export const SliderNumberField: React.FC<{
  label: string;
  value: number;
  min?: number | null;
  max?: number | null;
  /** Where the slider ends when the values people use are far below max; the number
   * box still takes up to max. */
  sliderMax?: number;
  step?: number | null;
  defaultValue?: number;
  unit?: string;
  hint?: string;
  placeholder?: string;
  onChange: (value: number) => void;
  onReset?: () => void;
}> = ({
  label,
  value,
  min,
  max,
  sliderMax,
  step,
  defaultValue,
  unit,
  hint,
  placeholder,
  onChange,
  onReset,
}) => {
  const { t } = useI18n();
  const hasBoundedRange =
    min != null &&
    max != null &&
    Number.isFinite(min) &&
    Number.isFinite(max) &&
    max > min &&
    max - min <= MAX_SLIDER_SPAN;

  const sliderEnd = hasBoundedRange ? Math.max(Math.min(sliderMax ?? max, max), min + 1) : 0;

  const isModified = defaultValue !== undefined && Number.isFinite(value) && value !== defaultValue;

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between gap-2">
        <label
          className="text-[0.6875rem] text-[var(--rf-text-muted)] truncate"
          title={hint || label}
        >
          {label}
          {unit && <span className="text-[var(--rf-text-dim)] ml-1">({unit})</span>}
        </label>
        <div className="flex items-center gap-1.5 shrink-0">
          {(onReset || (defaultValue !== undefined && isModified)) && (
            <button
              type="button"
              onClick={() => {
                if (onReset) onReset();
                else if (defaultValue !== undefined) onChange(defaultValue);
              }}
              title={t("Reset to default")}
              className="text-[0.6875rem] text-[var(--rf-text-dim)] hover:text-[var(--rf-accent)] cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
            </button>
          )}
          <input
            type="number"
            aria-label={label}
            min={min ?? undefined}
            max={max ?? undefined}
            step={step ?? "any"}
            placeholder={placeholder}
            value={Number.isFinite(value) ? value : ""}
            onChange={(e) => {
              const raw = e.target.value;
              if (raw === "") return;
              const num = Number(raw);
              if (Number.isFinite(num)) onChange(num);
            }}
            className="rf-input w-20 px-2 py-0.5 text-xs text-right tabular-nums"
          />
        </div>
      </div>
      {hasBoundedRange && (
        <input
          type="range"
          aria-label={label}
          min={min!}
          max={Math.max(sliderEnd, Number.isFinite(value) ? Math.min(value, max!) : 0)}
          step={step ?? (Number.isInteger(min) && Number.isInteger(max) ? 1 : 0.01)}
          value={Math.min(max!, Math.max(min!, Number.isFinite(value) ? value : min!))}
          onChange={(e) => onChange(Number(e.target.value))}
          className="w-full h-1.5 accent-[var(--rf-accent)] cursor-pointer"
        />
      )}
    </div>
  );
};
