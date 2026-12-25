import { useEffect, useEffectEvent, useRef, useState } from "react";
import { apiFetch } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { downloadLabel } from "@/lib/toolDownloads";
import {
  TemplateOptionField,
  type TemplateOptionLike,
} from "@/components/templates/TemplateOptionField";
import { useI18n } from "@/i18n/useI18n";
import { panelSelection } from "@/lib/workflowPanel";
import { OptionGroups } from "@/components/templates/OptionGroups";
import { OptionList } from "@/components/templates/OptionList";
import { X } from "lucide-react";
import { taskName } from "@/lib/taskNames";
import { Badge } from "@/components/ui/Badge";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { IconButton } from "@/components/ui/IconButton";

interface WorkflowOption extends TemplateOptionLike {
  advanced?: boolean;
  /** Shown only while one of these switches has this value. */
  requires?: Array<{ template: string; key: string; value?: unknown }>;
  requires_all?: Array<{ template: string; key: string; value?: unknown }>;
  targets?: Array<{ template: string; key: string }>;
}

interface WorkflowRow {
  template: string;
  title: string;
  tasks: string[];
  images: number;
  installed: boolean;
  missing?: string[];
  /** Bytes its missing files take, and the VRAM a run needs (estimated). */
  download_bytes?: number | null;
  vram_bytes?: number | null;
  /** The workflow's own model, when it runs that instead of the selected one. */
  model?: string | null;
  source: "model" | "tool";
  mask: boolean;
  /** Whether the workflow reads a prompt and a negative prompt. */
  prompt?: boolean;
  negative?: boolean;
  options: WorkflowOption[];
}

export interface WorkflowChoice {
  template: string;
  as_is: boolean;
  values: Record<string, unknown>;
  needsPrompt: boolean;
  takesNegative: boolean;
  usesMask: boolean;
  /** Images after the current one, for workflows that take several (data URLs). */
  extraImages: string[];
  /** How many more images the workflow needs before it can run. */
  missingImages: number;
}

/** ComfyUI workflows that run on the current image, with their own options. */
export function WorkflowPanel({
  checkpoint,
  wanted = "",
  onChange,
  source,
}: {
  checkpoint: string;
  /** The workflow to open on, when the model has it. */
  wanted?: string;
  onChange: (choice: WorkflowChoice | null) => void;
  /** The image being edited, drawn beneath crop regions. */
  source?: string | null;
}) {
  const { t } = useI18n();
  const [rows, setRows] = useState<WorkflowRow[]>([]);
  const [template, setTemplate] = useState("");
  const [values, setValues] = useState<Record<string, unknown>>({});
  const [extras, setExtras] = useState<string[]>([]);

  // The page draws its effects again each time it is shown: a workflow asked for is opened
  // once, or coming back would put it in place of the one chosen since.
  const opened = useRef("");
  const load = useEffectEvent(async (isLive: () => boolean) => {
    try {
      const res = await apiFetch<{ model: WorkflowRow[]; tools: WorkflowRow[] }>(
        `/api/v1/editor/workflows?checkpoint=${encodeURIComponent(checkpoint)}`,
      );
      if (!isLive()) return; // Another model was chosen meanwhile.
      const next = [...res.model, ...res.tools].filter((row) => row.images >= 1);
      setRows(next);
      // Every workflow fetches its missing files when it first runs.
      const asked =
        wanted !== opened.current && next.some((row) => row.template === wanted) ? wanted : "";
      if (asked) opened.current = asked;
      if ((asked && asked !== template) || !next.some((row) => row.template === template)) {
        setTemplate(asked || next[0]?.template || "");
        setValues({});
        setExtras([]);
      }
    } catch {
      if (isLive()) setRows([]);
    }
  });
  useEffect(() => {
    let live = true;
    // oxlint-disable-next-line react/set-state-in-effect -- the loader fetches before it sets state
    void load(() => live);
    return () => {
      live = false;
    };
  }, [checkpoint, wanted]);

  const row = rows.find((item) => item.template === template) || null;
  const extraSlots = row ? Math.max(0, row.images - 1) : 0;
  // Settings behind a switch (turbo off, prompt enhancer on) show only in that state,
  // and only the settings shown are sent.
  // An untouched switch or choice counts as its default; only shown, set values go.
  const { shown, sent } = row
    ? panelSelection(row.template, row.options, values)
    : { shown: [] as WorkflowOption[], sent: {} };
  const report = useEffectEvent(() => {
    const given = extras.slice(0, extraSlots).filter(Boolean);
    onChange(
      row
        ? {
            template: row.template,
            as_is: row.source === "tool",
            values: sent,
            needsPrompt: row.prompt ?? row.source === "model",
            takesNegative: row.negative ?? row.source === "model",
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
    if (!file || !file.type.startsWith("image/")) return;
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

  // A workflow with missing files shows what they take: they download on its first run.
  const label = (item: WorkflowRow) => {
    const name = `${item.source === "model" ? t("Model") : t("Tool")}: ${t(item.title)}`;
    return item.installed
      ? name
      : downloadLabel({ label: name, bytes: item.download_bytes ?? null }, t);
  };

  return (
    <div className="space-y-3">
      <div className="space-y-1">
        <span className="rf-label block">{t("Workflow")}</span>
        <RfSelect
          size="sm"
          ariaLabel={t("Workflow")}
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
      </div>
      {row && row.tasks.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {row.tasks.map((task) => (
            <Badge key={task}>{t(taskName(task))}</Badge>
          ))}
        </div>
      )}
      {row && !row.installed && (
        <p className="rf-hint">
          {t("Its missing files download when it first runs; follow them under Downloads.")}
        </p>
      )}
      {row?.model && (
        <p className="rf-hint">
          {t("Runs its own model:")} {row.model}
        </p>
      )}
      {row?.mask && <p className="rf-hint">{t("Paint the area to change on the image.")}</p>}
      {extraSlots > 0 && (
        <div className="space-y-1">
          <p className="rf-label">{t("This workflow also takes these images:")}</p>
          {Array.from({ length: extraSlots }, (_, index) => (
            <div key={index} className="flex items-center gap-1">
              <label
                className="relative focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--rf-accent)] flex-1 min-w-0 flex min-h-9 items-center gap-2 text-xs cursor-pointer rf-input px-2 py-1"
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  pickExtra(index, e.dataTransfer.files?.[0]);
                }}
              >
                {extras[index] ? (
                  <img src={extras[index]} alt="" className="h-8 w-8 object-cover rounded" />
                ) : null}
                <span className="truncate">
                  {t("Image")} {index + 2}:{" "}
                  {extras[index] ? t("Change") : t("Choose or drop a file")}
                </span>
                <input
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  className="sr-only"
                  onChange={(e) => {
                    pickExtra(index, e.target.files?.[0]);
                    e.target.value = ""; // Choosing the same file again counts too.
                  }}
                />
              </label>
              {extras[index] && (
                <IconButton
                  icon={X}
                  label={`${t("Remove")} ${t("Image")} ${index + 2}`}
                  onClick={() =>
                    setExtras((current) => current.map((item, i) => (i === index ? "" : item)))
                  }
                />
              )}
            </div>
          ))}
        </div>
      )}
      <OptionList
        options={shown.filter((option) => !option.advanced)}
        idOf={(option) => option.name}
        value={(option) => (option.name in values ? values[option.name] : undefined)}
        onChange={(option, next) =>
          setValues((current) => {
            const out = { ...current };
            if (next === undefined) delete out[option.name];
            else out[option.name] = next;
            return out;
          })
        }
        source={source}
      />
      {shown.some((option) => option.advanced) && (
        <CollapsibleSection
          title={t("Advanced options")}
          badgeCount={shown.filter((option) => option.advanced && option.name in values).length}
        >
          <OptionGroups options={shown.filter((option) => option.advanced)} render={control} />
        </CollapsibleSection>
      )}
    </div>
  );
}
