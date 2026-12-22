import React, { useState } from "react";
import { RotateCcw } from "lucide-react";
import { apiFetch } from "@/api/client";
import { queueWrite } from "@/lib/pendingWrites";
import type { ModelConfigPayload, SamplingRow } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

const NumericSamplingInput: React.FC<{
  row: SamplingRow;
  onCommit: (value: number) => void;
}> = ({ row, onCommit }) => {
  const [editing, setEditing] = useState<string | null>(null);
  const display = editing !== null ? editing : String(row.value ?? "");

  return (
    <input
      type="number"
      step={row.step ?? (row.kind === "int" ? 1 : "any")}
      min={row.min}
      max={row.max}
      value={display}
      onChange={(e) => setEditing(e.target.value)}
      onBlur={() => {
        if (editing !== null && editing.trim() !== "") {
          const num = Number(editing);
          if (Number.isFinite(num) && num !== Number(row.value)) {
            onCommit(num);
          }
        }
        setEditing(null);
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter" && editing !== null && editing.trim() !== "") {
          const num = Number(editing);
          if (Number.isFinite(num)) {
            onCommit(num);
          }
          setEditing(null);
        }
      }}
      className="rf-input w-full px-2 py-1 text-xs tabular-nums"
    />
  );
};

export const SamplingPanel: React.FC<{
  checkpoint: string;
  config: ModelConfigPayload | null;
  performancePreset: string;
  onPerformanceChange: (preset: string) => void;
  /** The selected workflow ("" for Automatic): the returned options must be its. */
  workflow: string;
  /** The workflow's Turbo switch is on: it brings its own steps and CFG. */
  turbo?: boolean;
  onConfigUpdated: (config: ModelConfigPayload) => void;
}> = ({
  checkpoint,
  config,
  performancePreset,
  workflow,
  turbo = false,
  onPerformanceChange,
  onConfigUpdated,
}) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);

  const rows = config?.sampling?.rows || [];
  // Where the values come from, said once when every row shares it ("Workflow");
  // per row only when they differ (an override next to defaults).
  const sources = new Set(rows.map((row) => row.sourceLabel));
  const sharedSource = rows.length > 1 && sources.size === 1 ? rows[0].sourceLabel : null;
  if (!config || (rows.length === 0 && (config.performance_choices?.length ?? 0) === 0)) {
    return null;
  }

  const handleSamplingChange = async (action: string, field?: string, value?: unknown) => {
    if (!checkpoint) return;
    try {
      // Edits are written in order (the last one is the one kept), and a run
      // waits for them before it reads the settings it sends.
      const updated = await queueWrite(() =>
        apiFetch<ModelConfigPayload>("/api/v1/generation/model-overrides", {
          method: "PUT",
          body: JSON.stringify({
            checkpoint,
            action,
            field,
            value,
            performance: performancePreset,
            workflow,
          }),
        }),
      );
      onConfigUpdated(updated);
      if (updated.selected_performance) {
        onPerformanceChange(updated.selected_performance);
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Could not update sampling"));
    }
  };

  return (
    <div className="rf-panel rounded-xl p-3 space-y-2.5" data-section="sampling-panel">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-[var(--rf-text-muted)]">
          {t("Sampling")}
          {sharedSource && (
            <span className="ml-1.5 font-normal text-[0.625rem] text-[var(--rf-text-dim)]">
              · {sharedSource}
            </span>
          )}
        </span>
        <div className="flex items-center gap-2">
          {(config.performance_choices?.length ?? 0) > 0 && (
            <RfSelect
              size="sm"
              value={performancePreset}
              onChange={(val) => onPerformanceChange(val)}
              options={config.performance_choices || ["Model Defaults"]}
              className="min-w-[8rem]"
            />
          )}
          {config.sampling?.hasOverrides && (
            <button
              type="button"
              onClick={() => void handleSamplingChange("reset_all")}
              title={t("Reset all sampling overrides")}
              aria-label={t("Reset all sampling overrides")}
              className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline flex items-center gap-1 cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
            </button>
          )}
        </div>
      </div>

      {typeof config.sampling?.notice === "string" && config.sampling.notice && (
        <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">{config.sampling.notice}</p>
      )}

      {turbo && (
        <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
          {t("Turbo is on: it uses its own few steps and CFG. These values count when it is off.")}
        </p>
      )}
      <div className={`space-y-2 ${turbo ? "opacity-50" : ""}`}>
        {rows.map((row: SamplingRow) => {
          const isSelect = row.kind === "select" || row.kind === "combo";
          const isText = row.kind === "text";
          const choices = Array.from(
            new Set([
              ...(row.choices || []),
              ...(isSelect && row.value !== undefined && row.value !== ""
                ? [String(row.value)]
                : []),
            ]),
          );
          const canReset = Boolean(
            row.canReset || row.sourceKind === "override" || row.sourceKind === "custom",
          );

          return (
            <div key={row.key} className="grid grid-cols-12 items-center gap-2 text-xs">
              <div className="col-span-5 truncate" title={row.info ? t(row.info) : row.sourceTitle}>
                <div className="truncate">{t(row.label)}</div>
                {!sharedSource && (
                  <div className="text-[0.625rem] text-[var(--rf-text-dim)] truncate">
                    {row.sourceLabel}
                  </div>
                )}
              </div>
              <div className="col-span-7 flex items-center gap-1">
                {isSelect ? (
                  <RfSelect
                    size="sm"
                    value={String(row.value ?? "")}
                    onChange={(val) => void handleSamplingChange("edit", row.key, val)}
                    options={choices}
                    className="flex-1 min-w-0"
                  />
                ) : isText ? (
                  <input
                    type="text"
                    value={String(row.value ?? "")}
                    onChange={(e) => void handleSamplingChange("edit", row.key, e.target.value)}
                    className="rf-input w-full px-2 py-1 text-xs"
                  />
                ) : (
                  <NumericSamplingInput
                    key={`${row.key}-${String(row.value)}`}
                    row={row}
                    onCommit={(val) => void handleSamplingChange("edit", row.key, val)}
                  />
                )}
                {canReset && (
                  <button
                    type="button"
                    onClick={() => void handleSamplingChange("reset_field", row.key)}
                    title={t("Reset field")}
                    aria-label={`${t("Reset field")}: ${row.label}`}
                    className="p-1 text-[var(--rf-text-dim)] hover:text-[var(--rf-accent)] cursor-pointer shrink-0"
                  >
                    <RotateCcw className="w-3 h-3" />
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
