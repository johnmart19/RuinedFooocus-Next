import { useState } from "react";
import { Plus, Trash2 } from "lucide-react";

import type { ModelConfigPayload } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import {
  type ScheduledLoraExtraSource,
  type ScheduledLoraInterpolation,
  type ScheduledLoraMode,
  type ScheduledLoraSourceType,
  type ScheduledLoraState,
} from "@/components/create/scheduledLoraState";

const labelClass = "rf-label mb-1.5 block";

export function ScheduledLoraPanel({
  value,
  onChange,
  caps,
  fallbackLoras,
  fallbackCheckpoints,
  t,
}: {
  value: ScheduledLoraState;
  onChange: (next: ScheduledLoraState) => void;
  caps: ModelConfigPayload["lora_hooks"];
  fallbackLoras: string[];
  fallbackCheckpoints: string[];
  t: (key: string) => string;
}) {
  const [showExtraSources, setShowExtraSources] = useState(value.extraSources.length > 0);
  const supportsClip = caps?.clip !== false;
  const maxSources = caps?.max_sources ?? 8;

  const choicesFor = (kind: ScheduledLoraSourceType) => {
    const fromCaps = caps?.choices?.[kind];
    if (Array.isArray(fromCaps) && fromCaps.length > 0) return fromCaps;
    return kind === "checkpoint" ? fallbackCheckpoints : fallbackLoras;
  };

  const modeOptions: Array<{ value: ScheduledLoraMode; label: string }> = [
    { value: "off", label: t("Off") },
    { value: "keyframes", label: t("At chosen moments (keyframes)") },
    { value: "interpolated", label: t("A smooth change (interpolated)") },
    { value: "floats", label: t("List of strengths") },
  ];

  const sourceTypeOptions: Array<{ value: ScheduledLoraSourceType; label: string }> = [
    { value: "lora", label: t("LoRA") },
    { value: "checkpoint", label: t("Checkpoint") },
  ];

  const interpOptions: Array<{ value: ScheduledLoraInterpolation; label: string }> = [
    { value: "linear", label: t("Linear") },
    { value: "ease_in", label: t("Ease in") },
    { value: "ease_out", label: t("Ease out") },
    { value: "ease_in_out", label: t("Ease in / out") },
  ];

  const primaryChoices = choicesFor(value.sourceType);
  const maxExtra = Math.max(0, maxSources - (value.model ? 1 : 0));

  const addKeyframe = () => {
    const last = value.keyframes[value.keyframes.length - 1];
    const nextStart = Math.min(1, Number(((last?.start ?? 0) + 0.25).toFixed(2)));
    if (last && nextStart <= last.start) return;
    onChange({
      ...value,
      keyframes: [...value.keyframes, { start: nextStart, strength: last?.strength ?? 0 }],
    });
  };

  const updateKeyframe = (index: number, patch: { start?: number; strength?: number }) => {
    const next = value.keyframes.map((row, idx) =>
      idx === index
        ? {
            start: idx === 0 ? 0 : (patch.start ?? row.start),
            strength: patch.strength ?? row.strength,
          }
        : row,
    );
    onChange({ ...value, keyframes: next });
  };

  const removeKeyframe = (index: number) => {
    if (index === 0 || value.keyframes.length <= 1) return;
    onChange({
      ...value,
      keyframes: value.keyframes.filter((_, idx) => idx !== index),
    });
  };

  const addExtraSource = () => {
    if (value.extraSources.length >= maxExtra) return;
    const item: ScheduledLoraExtraSource = {
      type: "lora",
      name: "",
      model_strength: 1.0,
      clip_strength: 0.0,
    };
    setShowExtraSources(true);
    onChange({ ...value, extraSources: [...value.extraSources, item] });
  };

  const updateExtraSource = (index: number, patch: Partial<ScheduledLoraExtraSource>) => {
    onChange({
      ...value,
      extraSources: value.extraSources.map((src, idx) =>
        idx === index ? { ...src, ...patch } : src,
      ),
    });
  };

  const removeExtraSource = (index: number) => {
    onChange({
      ...value,
      extraSources: value.extraSources.filter((_, idx) => idx !== index),
    });
  };

  return (
    <div
      className="space-y-2 border-t border-[var(--rf-border)] pt-4"
      data-section="scheduled-lora"
    >
      <div className="rf-heading">{t("Change a LoRA while drawing (Scheduled LoRA)")}</div>
      <RfSelect
        size="sm"
        ariaLabel={t("Scheduled LoRA")}
        value={value.mode}
        onChange={(val) => onChange({ ...value, mode: val as ScheduledLoraMode })}
        options={modeOptions}
        className="w-full"
      />

      {value.mode !== "off" && (
        <div className="space-y-2 pt-1">
          <div className="grid grid-cols-3 gap-2">
            <label className="block">
              <span className={labelClass}>{t("Kind of file")}</span>
              <RfSelect
                size="sm"
                value={value.sourceType}
                onChange={(val) =>
                  onChange({
                    ...value,
                    sourceType: val as ScheduledLoraSourceType,
                    model: "",
                  })
                }
                options={sourceTypeOptions}
                className="w-full"
              />
            </label>
            <label className="block col-span-2">
              <span className={labelClass}>{t("File")}</span>
              <RfSelect
                size="sm"
                value={value.model}
                onChange={(val) => onChange({ ...value, model: val })}
                searchable
                options={[
                  {
                    value: "",
                    label:
                      value.sourceType === "checkpoint"
                        ? t("Select checkpoint...")
                        : t("Select LoRA..."),
                  },
                  ...primaryChoices.map((item) => ({ value: item, label: item })),
                ]}
                className="w-full"
              />
            </label>
          </div>

          <div className="space-y-1">
            <span className={labelClass}>{t("Effect on the picture (model)")}</span>
            <div className="flex items-center gap-2">
              <input
                type="range"
                aria-label={t("Effect on the picture (model)")}
                min={-2}
                max={2}
                step={0.05}
                value={Math.max(-2, Math.min(2, value.modelStrength))}
                onChange={(e) => onChange({ ...value, modelStrength: Number(e.target.value) })}
                className="flex-1"
              />
              <input
                type="number"
                aria-label={t("Effect on the picture (model)")}
                min={-20}
                max={20}
                step={0.05}
                value={value.modelStrength}
                onChange={(e) => onChange({ ...value, modelStrength: Number(e.target.value || 0) })}
                className="rf-input w-16 min-h-8 px-2 py-1 text-[0.8125rem] text-right font-mono text-xs"
              />
            </div>
          </div>

          {supportsClip && (
            <div className="space-y-1.5">
              <span className={labelClass}>{t("Effect on the words (CLIP)")}</span>
              <div className="flex items-center gap-2">
                <input
                  type="range"
                  aria-label={t("Effect on the words (CLIP)")}
                  min={-2}
                  max={2}
                  step={0.05}
                  value={Math.max(-2, Math.min(2, value.clipStrength))}
                  onChange={(e) => onChange({ ...value, clipStrength: Number(e.target.value) })}
                  className="flex-1"
                />
                <input
                  type="number"
                  aria-label={t("Effect on the words (CLIP)")}
                  min={-20}
                  max={20}
                  step={0.05}
                  value={value.clipStrength}
                  onChange={(e) =>
                    onChange({ ...value, clipStrength: Number(e.target.value || 0) })
                  }
                  className="rf-input w-16 min-h-8 px-2 py-1 text-[0.8125rem] text-right font-mono text-xs"
                />
              </div>
              <label className="flex items-center gap-1.5 cursor-pointer text-xs">
                <input
                  type="checkbox"
                  checked={value.scheduleClip}
                  onChange={(e) => onChange({ ...value, scheduleClip: e.target.checked })}
                />
                <span>{t("Change the effect on the words too (CLIP)")}</span>
              </label>
            </div>
          )}

          {value.mode === "keyframes" && (
            <div className="space-y-1.5 pt-1 border-t border-[var(--rf-border)]">
              <div className="flex items-center justify-between">
                <span className="text-xs text-[var(--rf-text-muted)]">
                  {t("0 is the first step, 1 the last.")}
                </span>
                <button
                  type="button"
                  onClick={addKeyframe}
                  disabled={
                    value.keyframes.length >= 100 ||
                    (value.keyframes[value.keyframes.length - 1]?.start ?? 0) >= 1
                  }
                  className="rf-btn-secondary min-h-7 px-2.5 text-xs flex items-center gap-1 disabled:opacity-40"
                >
                  <Plus className="w-3 h-3" />
                  <span>{t("Add keyframe")}</span>
                </button>
              </div>
              <div className="space-y-1">
                {value.keyframes.map((row, idx) => (
                  <div key={idx} className="grid grid-cols-[1fr_1fr_auto] gap-1.5 items-center">
                    <div>
                      {idx === 0 && (
                        <span className="text-xs text-[var(--rf-text-muted)] block">
                          {t("Start")}
                        </span>
                      )}
                      <input
                        type="number"
                        min={idx === 0 ? 0 : 0.01}
                        max={1}
                        step={0.05}
                        readOnly={idx === 0}
                        value={row.start}
                        onChange={(e) =>
                          updateKeyframe(idx, { start: Number(e.target.value || 0) })
                        }
                        className="rf-input w-full min-h-8 px-2 py-1 text-[0.8125rem] read-only:opacity-60"
                      />
                    </div>
                    <div>
                      {idx === 0 && (
                        <span className="text-xs text-[var(--rf-text-muted)] block">
                          {t("Strength")}
                        </span>
                      )}
                      <input
                        type="number"
                        min={-20}
                        max={20}
                        step={0.05}
                        value={row.strength}
                        onChange={(e) =>
                          updateKeyframe(idx, { strength: Number(e.target.value || 0) })
                        }
                        className="rf-input w-full min-h-8 px-2 py-1 text-[0.8125rem]"
                      />
                    </div>
                    <button
                      type="button"
                      onClick={() => removeKeyframe(idx)}
                      disabled={idx === 0}
                      title={t("Remove keyframe")}
                      aria-label={t("Remove keyframe")}
                      className="rf-btn-ghost grid h-8 w-8 shrink-0 cursor-pointer place-items-center disabled:opacity-30 self-end"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          {value.mode === "interpolated" && (
            <div className="space-y-2 pt-1 border-t border-[var(--rf-border)]">
              <label className="block">
                <span className={labelClass}>{t("Shape of the change")}</span>
                <RfSelect
                  size="sm"
                  value={value.interpolation}
                  onChange={(val) =>
                    onChange({ ...value, interpolation: val as ScheduledLoraInterpolation })
                  }
                  options={interpOptions}
                  className="w-full"
                />
              </label>
              <div className="grid grid-cols-2 gap-2">
                <label className="block">
                  <span className={labelClass}>{t("Start")}</span>
                  <input
                    type="number"
                    min={0}
                    max={0.99}
                    step={0.05}
                    value={value.start}
                    onChange={(e) => onChange({ ...value, start: Number(e.target.value || 0) })}
                    className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem] font-mono"
                  />
                </label>
                <label className="block">
                  <span className={labelClass}>{t("End")}</span>
                  <input
                    type="number"
                    min={0.01}
                    max={1}
                    step={0.05}
                    value={value.end}
                    onChange={(e) => onChange({ ...value, end: Number(e.target.value || 1) })}
                    className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem] font-mono"
                  />
                </label>
                <label className="block">
                  <span className={labelClass}>{t("Start strength")}</span>
                  <input
                    type="number"
                    min={0}
                    max={10}
                    step={0.05}
                    value={value.strengthStart}
                    onChange={(e) =>
                      onChange({ ...value, strengthStart: Number(e.target.value || 0) })
                    }
                    className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem] font-mono"
                  />
                </label>
                <label className="block">
                  <span className={labelClass}>{t("End strength")}</span>
                  <input
                    type="number"
                    min={0}
                    max={10}
                    step={0.05}
                    value={value.strengthEnd}
                    onChange={(e) =>
                      onChange({ ...value, strengthEnd: Number(e.target.value || 0) })
                    }
                    className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem] font-mono"
                  />
                </label>
              </div>
              <label className="block">
                <span className={labelClass}>{t("Number of small steps (keyframes)")}</span>
                <input
                  type="number"
                  min={2}
                  max={100}
                  step={1}
                  value={value.keyframeCount}
                  onChange={(e) =>
                    onChange({
                      ...value,
                      keyframeCount: Math.max(2, Math.min(100, Number(e.target.value || 2))),
                    })
                  }
                  className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem] font-mono"
                />
              </label>
            </div>
          )}

          {value.mode === "floats" && (
            <label className="block pt-1 border-t border-[var(--rf-border)]">
              <span className={labelClass}>{t("List of strengths")}</span>
              <input
                type="text"
                value={value.strengthsText}
                placeholder="1, 0.5, 0"
                onChange={(e) => onChange({ ...value, strengthsText: e.target.value })}
                className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem] font-mono"
              />
            </label>
          )}

          <div className="pt-1 border-t border-[var(--rf-border)] space-y-1.5">
            <div className="flex items-center justify-between">
              <button
                type="button"
                onClick={() => setShowExtraSources((prev) => !prev)}
                className="text-xs font-medium text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
              >
                {t("More LoRAs or models")} ({value.extraSources.length})
              </button>
              <button
                type="button"
                onClick={addExtraSource}
                disabled={value.extraSources.length >= maxExtra}
                className="rf-btn-secondary min-h-7 px-2.5 text-xs flex items-center gap-1 disabled:opacity-40"
              >
                <Plus className="w-3 h-3" />
                <span>{t("Add source")}</span>
              </button>
            </div>

            {showExtraSources && value.extraSources.length > 0 && (
              <div className="space-y-2">
                {value.extraSources.map((src, idx) => {
                  const srcChoices = choicesFor(src.type);
                  return (
                    <div
                      key={idx}
                      className="rounded-lg border border-[var(--rf-border)] p-2 space-y-1.5"
                    >
                      <div className="flex items-center gap-1.5">
                        <RfSelect
                          size="sm"
                          ariaLabel={t("Kind of file")}
                          value={src.type}
                          onChange={(val) =>
                            updateExtraSource(idx, {
                              type: val as ScheduledLoraSourceType,
                              name: "",
                            })
                          }
                          options={sourceTypeOptions}
                          className="w-28 shrink-0"
                        />
                        <RfSelect
                          size="sm"
                          ariaLabel={t("File")}
                          value={src.name}
                          onChange={(val) => updateExtraSource(idx, { name: val })}
                          searchable
                          options={[
                            {
                              value: "",
                              label:
                                src.type === "checkpoint"
                                  ? t("Select checkpoint...")
                                  : t("Select LoRA..."),
                            },
                            ...srcChoices.map((item) => ({ value: item, label: item })),
                          ]}
                          className="flex-1 min-w-0"
                        />
                        <button
                          type="button"
                          onClick={() => removeExtraSource(idx)}
                          title={t("Remove source")}
                          aria-label={t("Remove source")}
                          className="rf-btn-ghost grid h-8 w-8 shrink-0 cursor-pointer place-items-center"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                      <div className={supportsClip ? "grid grid-cols-2 gap-1.5" : ""}>
                        <label className="block">
                          <span className={labelClass}>{t("Effect on the picture (model)")}</span>
                          <input
                            type="number"
                            min={-20}
                            max={20}
                            step={0.05}
                            value={src.model_strength}
                            onChange={(e) =>
                              updateExtraSource(idx, {
                                model_strength: Number(e.target.value || 0),
                              })
                            }
                            className="rf-input w-full min-h-8 px-2 py-1 text-[0.8125rem] font-mono"
                          />
                        </label>
                        {supportsClip && (
                          <label className="block">
                            <span className={labelClass}>{t("Effect on the words (CLIP)")}</span>
                            <input
                              type="number"
                              min={-20}
                              max={20}
                              step={0.05}
                              value={src.clip_strength}
                              onChange={(e) =>
                                updateExtraSource(idx, {
                                  clip_strength: Number(e.target.value || 0),
                                })
                              }
                              className="rf-input w-full min-h-8 px-2 py-1 text-[0.8125rem] font-mono"
                            />
                          </label>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
