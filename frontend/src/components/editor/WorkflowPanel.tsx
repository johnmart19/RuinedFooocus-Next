import { useEffect, useEffectEvent, useState } from "react";
import { apiFetch } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import {
  TemplateOptionField,
  type TemplateOptionLike,
} from "@/components/templates/TemplateOptionField";
import { useI18n } from "@/i18n/useI18n";

export interface WorkflowOption extends TemplateOptionLike {
  advanced?: boolean;
}

interface WorkflowRow {
  template: string;
  title: string;
  tasks: string[];
  images: number;
  installed: boolean;
  missing?: string[];
  /** The workflow's own model, when it runs that instead of the selected one. */
  model?: string | null;
  source: "model" | "tool";
  mask: boolean;
  options: WorkflowOption[];
}

export interface WorkflowChoice {
  template: string;
  as_is: boolean;
  values: Record<string, unknown>;
  needsPrompt: boolean;
  usesMask: boolean;
  /** Images after the current one, for workflows that take several (data URLs). */
  extraImages: string[];
  /** How many more images the workflow needs before it can run. */
  missingImages: number;
}

/** ComfyUI workflows that run on the current image, with their own options. */
export function WorkflowPanel({
  checkpoint,
  onChange,
}: {
  checkpoint: string;
  onChange: (choice: WorkflowChoice | null) => void;
}) {
  const { t } = useI18n();
  const [rows, setRows] = useState<WorkflowRow[]>([]);
  const [template, setTemplate] = useState("");
  const [values, setValues] = useState<Record<string, unknown>>({});
  const [extras, setExtras] = useState<string[]>([]);

  const load = useEffectEvent(async () => {
    try {
      const res = await apiFetch<{ model: WorkflowRow[]; tools: WorkflowRow[] }>(
        `/api/v1/editor/workflows?checkpoint=${encodeURIComponent(checkpoint)}`,
      );
      const next = [...res.model, ...res.tools].filter((row) => row.images >= 1);
      setRows(next);
      // Every workflow fetches its missing files when it first runs.
      if (!next.some((row) => row.template === template)) {
        setTemplate(next[0]?.template || "");
        setValues({});
        setExtras([]);
      }
    } catch {
      setRows([]);
    }
  });
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- the loader fetches before it sets state
    void load();
  }, [checkpoint]);

  const row = rows.find((item) => item.template === template) || null;
  const extraSlots = row ? Math.max(0, row.images - 1) : 0;
  const report = useEffectEvent(() => {
    const given = extras.slice(0, extraSlots).filter(Boolean);
    onChange(
      row
        ? {
            template: row.template,
            as_is: row.source === "tool",
            values,
            needsPrompt: row.source === "model",
            usesMask: row.mask,
            extraImages: given,
            missingImages: extraSlots - given.length,
          }
        : null,
    );
  });
  useEffect(() => {
    report();
  }, [row, values, extras]);

  const pickExtra = (index: number, file: File | undefined) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () =>
      setExtras((current) => {
        const next = [...current];
        next[index] = String(reader.result || "");
        return next;
      });
    reader.readAsDataURL(file);
  };

  const set = (name: string, value: unknown) =>
    setValues((current) => ({ ...current, [name]: value }));
  const value = (option: WorkflowOption) =>
    option.name in values ? values[option.name] : option.default;

  const control = (option: WorkflowOption) => (
    <TemplateOptionField
      key={option.name}
      option={option}
      value={value(option)}
      onChange={(next) => set(option.name, next)}
    />
  );

  const label = (item: WorkflowRow) =>
    `${item.source === "model" ? t("Model") : t("Tool")}: ${item.title}${
      item.installed ? "" : ` (${t("downloads its files on the first run")})`
    }`;

  return (
    <div className="space-y-2">
      <label className="text-xs font-semibold text-[var(--rf-text-muted)]">{t("Workflow")}</label>
      <RfSelect
        size="sm"
        value={template}
        onChange={(next) => {
          if (rows.some((item) => item.template === next)) {
            setTemplate(next);
            setValues({});
            setExtras([]);
          }
        }}
        searchable
        options={rows.map((item) => ({ value: item.template, label: label(item) }))}
        className="w-full"
      />
      {row?.model && (
        <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
          {t("Runs its own model:")} {row.model}
        </p>
      )}
      {row?.mask && (
        <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
          {t("Paint the area to change on the image.")}
        </p>
      )}
      {extraSlots > 0 && (
        <div className="space-y-1">
          <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
            {t("This workflow also takes these images:")}
          </p>
          {Array.from({ length: extraSlots }, (_, index) => (
            <label
              key={index}
              className="flex items-center gap-2 text-[0.6875rem] cursor-pointer rf-input px-2 py-1"
            >
              {extras[index] ? (
                <img src={extras[index]} alt="" className="h-8 w-8 object-cover rounded" />
              ) : null}
              <span>
                {t("Image")} {index + 2}: {extras[index] ? t("Change") : t("Choose a file")}
              </span>
              <input
                type="file"
                accept="image/png,image/jpeg,image/webp"
                className="hidden"
                onChange={(e) => pickExtra(index, e.target.files?.[0])}
              />
            </label>
          ))}
        </div>
      )}
      {row && row.tasks.length > 0 && (
        <div className="flex flex-wrap gap-1 text-[0.625rem]">
          {row.tasks.map((task) => (
            <span key={task} className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)]">
              {t(task)}
            </span>
          ))}
        </div>
      )}
      {row && row.options.filter((option) => !option.advanced).map(control)}
      {row && row.options.some((option) => option.advanced) && (
        <details className="text-[0.6875rem]">
          <summary className="cursor-pointer text-[var(--rf-text-muted)]">{t("Advanced")}</summary>
          <div className="space-y-2 pt-2">
            {row.options.filter((option) => option.advanced).map(control)}
          </div>
        </details>
      )}
    </div>
  );
}
