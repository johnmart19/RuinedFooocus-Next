import React, { useEffect, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import { apiFetch } from "@/api/client";
import { queueWrite } from "@/lib/pendingWrites";
import type { ModelConfigPayload, SamplingRow } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

const NumericSamplingInput: React.FC<{
  row: SamplingRow;
  onCommit: (value: number) => void;
}> = ({ row, onCommit }) => {
  const { t } = useI18n();
  const [editing, setEditing] = useState<string | null>(null);
  const display = editing !== null ? editing : String(row.value ?? "");

  return (
    <input
      type="number"
      aria-label={t(row.label)}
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
          if (Number.isFinite(num) && num !== Number(row.value)) {
            onCommit(num);
          }
          setEditing(null);
        }
      }}
      className="rf-input h-8 w-full px-2.5 text-[0.8125rem] tabular-nums"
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
  const shown = useRef("");
  useEffect(() => {
    shown.current = `${checkpoint}|${performancePreset}`;
  });

  const rows = config?.sampling?.rows || [];
  // Where a changed value comes from is said beside it; the model's own need no note.
  const sources = new Set(rows.map((row) => row.sourceLabel));
  const sharedSource = rows.length > 1 && sources.size === 1 ? rows[0].sourceLabel : null;
  if (!config || (rows.length === 0 && (config.performance_choices?.length ?? 0) === 0)) {
    return null;
  }

  const handleSamplingChange = async (action: string, field?: string, value?: unknown) => {
    if (!checkpoint) return;
    const askedFor = `${checkpoint}|${performancePreset}`;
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
      // A model or preset picked while the server saved stays picked.
      if (updated.selected_performance && shown.current === askedFor) {
        onPerformanceChange(updated.selected_performance);
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Could not update sampling"));
    }
  };

  // Closed, the section still says what runs: "Steps 30 · CFG 4".
  const values = rows
    .filter((row) => ["custom_steps", "cfg"].includes(row.key))
    .map((row) => `${t(row.label)} ${String(row.value ?? "")}`)
    .join(" · ");

  return (
    <CollapsibleSection
      title={t("Sampling")}
      subtitle={turbo ? t("Turbo mode") : values}
      badgeCount={rows.filter((row) => row.canReset).length}
    >
      <div className="space-y-3" data-section="sampling-panel">
        {((config.performance_choices?.length ?? 0) > 0 || config.sampling?.hasOverrides) && (
          <div className="grid grid-cols-12 items-center gap-2">
            <span className="rf-label col-span-4">{t("Preset")}</span>
            <div className="col-span-8 flex items-center gap-1">
              {(config.performance_choices?.length ?? 0) > 0 && (
                <RfSelect
                  size="sm"
                  ariaLabel={t("Preset")}
                  value={performancePreset}
                  onChange={(val) => onPerformanceChange(val)}
                  options={config.performance_choices || ["Model Defaults"]}
                  className="min-w-0 flex-1"
                />
              )}
              {config.sampling?.hasOverrides && (
                <IconButton
                  icon={RotateCcw}
                  label={t("Reset all sampling overrides")}
                  onClick={() => void handleSamplingChange("reset_all")}
                />
              )}
            </div>
          </div>
        )}

        {typeof config.sampling?.notice === "string" && config.sampling.notice && (
          <p className="rf-hint">{config.sampling.notice}</p>
        )}

        {turbo && (
          <p className="rf-hint">
            {t(
              "Turbo is on: it uses its own few steps and CFG. These values count when it is off.",
            )}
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
              <div key={row.key} className="grid grid-cols-12 items-center gap-2">
                <div
                  className="col-span-4 truncate"
                  title={row.info ? t(row.info) : row.sourceTitle}
                >
                  <div className="rf-label truncate">{t(row.label)}</div>
                  {!sharedSource && row.canReset && (
                    <div className="rf-hint truncate">{row.sourceLabel}</div>
                  )}
                </div>
                <div className="col-span-8 flex items-center gap-1">
                  {isSelect ? (
                    <RfSelect
                      size="sm"
                      ariaLabel={t(row.label)}
                      value={String(row.value ?? "")}
                      onChange={(val) => void handleSamplingChange("edit", row.key, val)}
                      options={choices}
                      className="flex-1 min-w-0"
                    />
                  ) : isText ? (
                    // The model's own; the server takes no edit of it here.
                    <span className="min-w-0 truncate px-2.5 text-[0.8125rem] tabular-nums">
                      {String(row.value ?? "")}
                    </span>
                  ) : (
                    <NumericSamplingInput
                      row={row}
                      onCommit={(val) => void handleSamplingChange("edit", row.key, val)}
                    />
                  )}
                  {canReset && (
                    <IconButton
                      icon={RotateCcw}
                      label={`${t("Reset field")}: ${t(row.label)}`}
                      onClick={() => void handleSamplingChange("reset_field", row.key)}
                    />
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </CollapsibleSection>
  );
};
