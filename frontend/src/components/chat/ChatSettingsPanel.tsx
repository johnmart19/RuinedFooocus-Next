import { useEffect, useRef, type ReactNode } from "react";
import { AudioLines, ChevronRight, Download, Loader2, Play, Power, X } from "lucide-react";
import type { ChatModelItem } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { Badge } from "@/components/ui/Badge";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { Field } from "@/components/ui/Field";
import { IconButton } from "@/components/ui/IconButton";
import { SIDE_PANEL } from "@/components/ui/sidePanel";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { SAMPLING } from "@/components/chat/sampling";
import { useI18n } from "@/i18n/useI18n";
import { drafterTitles, projectorTitle } from "@/lib/chatModelNames";
import { formatSize } from "@/lib/formatSize";

export type SettingsSection = "model" | "answers" | "pictures" | "context" | "memory";

/** Settings beside the conversation; over it in a small window. */
export function ChatSettingsPanel({
  title,
  shown,
  onClose,
  children,
}: {
  title: string;
  /** The section it was opened for, brought into view. */
  shown?: SettingsSection;
  onClose: () => void;
  children: ReactNode;
}) {
  const { t } = useI18n();
  const box = useRef<HTMLElement>(null);
  useEffect(() => {
    box.current?.focus();
    if (shown) {
      box.current?.querySelector(`[data-section="${shown}"]`)?.scrollIntoView({ block: "nearest" });
    }
  }, [shown]);
  return (
    <aside
      ref={box}
      tabIndex={-1}
      aria-label={title}
      onKeyDown={(event) => {
        if (event.key !== "Escape" || event.defaultPrevented) return;
        event.preventDefault();
        onClose();
      }}
      className={`flex flex-col outline-none ${SIDE_PANEL}`}
    >
      <div className="flex items-center justify-between gap-2 border-b border-[var(--rf-border)] py-2 pl-4 pr-2">
        <h2 className="rf-heading">{title}</h2>
        <IconButton icon={X} label={t("Close")} onClick={onClose} />
      </div>
      <div className="flex-1 space-y-2 overflow-y-auto p-3">{children}</div>
    </aside>
  );
}

/** The one line of Chat settings about voice: it has settings of its own. */
export function VoiceSettingsLink({ onOpen }: { onOpen: () => void }) {
  const { t } = useI18n();
  return (
    <button
      type="button"
      onClick={onOpen}
      className="rf-btn-ghost flex min-h-9 w-full cursor-pointer items-center gap-2 px-3 text-left text-[0.8125rem] font-semibold"
    >
      <AudioLines className="h-4 w-4 shrink-0" />
      <span className="min-w-0 flex-1">{t("Voice settings")}</span>
      <ChevronRight className="h-4 w-4 shrink-0" />
    </button>
  );
}

/** The model's state, its helper files, and loading or unloading it. */
export function ModelSettings({
  name,
  file,
  state,
  notes,
  runtime,
  model,
  installed,
  loaded,
  busy,
  onLoad,
  onUnload,
  projector,
  projectors,
  showProjector,
  onProjector,
  reader,
  drafter,
  onDrafter,
  measuring,
  onMeasure,
}: {
  name: string;
  file: string;
  state: ReactNode;
  /** What is special about the loaded model. */
  notes: string[];
  /** What it runs on, for those who look under Advanced. */
  runtime: string[];
  model: ChatModelItem | undefined;
  installed: boolean;
  loaded: boolean;
  busy: boolean;
  onLoad: () => void;
  onUnload: () => void;
  projector: string;
  projectors: string[];
  showProjector: boolean;
  onProjector: (value: string) => void;
  /** The model's own picture reader, while it is not on this PC. */
  reader: {
    bytes: number | null;
    percent: number | null;
    wanted: boolean;
    onWanted: (on: boolean) => void;
    onInstall: () => void;
  } | null;
  drafter: string;
  onDrafter: (value: string) => void;
  measuring: boolean;
  onMeasure: () => void;
}) {
  const { t } = useI18n();
  const drafters = model?.drafters ?? [];
  const titles = drafterTitles(drafters);
  const drafterName = (value: string) =>
    value === "Built-in" ? t("Built-in MTP") : (titles[value] ?? value);
  const [tuned, depth] = drafter.split("@");
  // The list names the one inside the model's own file so.
  const autoDrafter = drafterName(
    model?.drafter === "built-in (MTP)" ? "Built-in" : (model?.drafter ?? ""),
  );
  if (!name) return <p className="rf-hint">{t("No chat model is installed yet")}</p>;
  return (
    <>
      <div className="space-y-1">
        <p title={file} className="text-[0.8125rem] font-medium [overflow-wrap:anywhere]">
          {name}
        </p>
        <div className="text-[0.8125rem] text-[var(--rf-text-muted)]">{state}</div>
        {notes.length > 0 && <p className="rf-hint">{notes.join(" · ")}</p>}
      </div>
      {reader && !installed && (
        <label className="flex cursor-pointer items-start gap-2 text-[0.8125rem]">
          <input
            type="checkbox"
            checked={reader.wanted}
            onChange={(event) => reader.onWanted(event.target.checked)}
            className="mt-0.5"
          />
          {t("With its vision projector ({size}): it can read pictures", {
            size: formatSize(reader.bytes),
          })}
        </label>
      )}
      {reader && installed && (
        <button
          type="button"
          onClick={reader.onInstall}
          disabled={reader.percent !== null}
          className="rf-btn-secondary flex min-h-9 w-full cursor-pointer items-center justify-center gap-1.5 px-2 text-[0.8125rem]"
        >
          <Download className="h-4 w-4 shrink-0" />
          {reader.percent !== null
            ? t("Downloading: {percent}%. You can use it when it is done.", {
                percent: reader.percent,
              })
            : t("Download its reader ({size})", { size: formatSize(reader.bytes) })}
        </button>
      )}
      <div className="grid grid-cols-2 gap-2">
        <button
          type="button"
          onClick={onLoad}
          disabled={!name || busy}
          className="rf-btn-secondary flex min-h-8 cursor-pointer items-center justify-center gap-1.5 px-2 text-[0.8125rem]"
        >
          {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
          {installed ? t("Load now") : t("Download & Load")}
        </button>
        <button
          type="button"
          onClick={onUnload}
          disabled={busy || !loaded}
          title={loaded ? undefined : t("No chat model is loaded")}
          className="rf-btn-secondary flex min-h-8 cursor-pointer items-center justify-center gap-1.5 px-2 text-[0.8125rem]"
        >
          <Power className="h-4 w-4" />
          {t("Unload")}
        </button>
      </div>
      <details>
        <summary className="rf-label min-h-6 cursor-pointer select-none">{t("Advanced")}</summary>
        <div className="mt-3 space-y-3">
          <p className="rf-hint [overflow-wrap:anywhere]">{[file, ...runtime].join(" · ")}</p>
          {showProjector && (
            <Field
              label={t("Vision projector")}
              hint={t("The part of a model that reads pictures. Auto picks the matching one.")}
            >
              <RfSelect
                size="sm"
                ariaLabel={t("Vision projector")}
                value={projector}
                onChange={onProjector}
                options={[
                  { value: "Auto", label: t("Auto") },
                  { value: "None", label: t("No vision projector") },
                  ...projectors.map((file) => ({
                    value: file,
                    label: projectorTitle(file),
                    // The projector named for the selected model (dropped in by hand).
                    detail:
                      model?.suggested_projector === file ? t("Matches this model") : undefined,
                  })),
                ]}
                className="w-full"
              />
            </Field>
          )}
          {drafters.length > 0 && (
            <Field
              label={t("Drafter")}
              hint={t(
                "Measures no drafter and each drafter on this PC (Chat unloads meanwhile) and keeps the fastest.",
              )}
            >
              <RfSelect
                size="sm"
                ariaLabel={t("Drafter")}
                value={drafter}
                onChange={onDrafter}
                options={[
                  {
                    value: "Auto",
                    label: t("Auto"),
                    detail: model?.drafter
                      ? t("Uses {name}", { name: autoDrafter })
                      : t("Uses no drafter"),
                  },
                  { value: "None", label: t("No drafter") },
                  ...drafters.map((value) => ({
                    value,
                    label: drafterName(value),
                    detail: value === "Built-in" ? undefined : value,
                  })),
                  // Find fastest may save a drafter with the depth that won ("Built-in@3").
                  ...(depth
                    ? [
                        {
                          value: drafter,
                          label: t("{name}, {count} tokens per step", {
                            name: drafterName(tuned),
                            count: depth,
                          }),
                        },
                      ]
                    : []),
                ]}
                className="w-full"
              />
              <p className="rf-hint">
                {t("A small helper model that guesses words ahead, so replies can come faster.")}
              </p>
              <button
                type="button"
                onClick={onMeasure}
                disabled={measuring}
                className="rf-btn-secondary flex min-h-8 w-full cursor-pointer items-center justify-center gap-1.5 px-2 text-[0.8125rem]"
              >
                {measuring && <Loader2 className="h-4 w-4 animate-spin" />}
                {measuring ? t("Measuring...") : t("Find fastest")}
              </button>
            </Field>
          )}
        </div>
      </details>
    </>
  );
}

/** How replies are written: variety, length, reasoning, and the finer sampling values. */
export function AnswerSettings({
  sampling,
  onSampling,
  reasoning,
  onReasoning,
}: {
  sampling: typeof SAMPLING;
  onSampling: (values: typeof SAMPLING) => void;
  reasoning: string;
  onReasoning: (value: string) => void;
}) {
  const { t } = useI18n();
  const slider = (
    key: keyof typeof SAMPLING,
    label: string,
    min: number,
    max: number,
    step: number,
    sliderMax?: number,
  ) => (
    <SliderNumberField
      label={label}
      value={sampling[key]}
      min={min}
      max={max}
      sliderMax={sliderMax}
      step={step}
      defaultValue={SAMPLING[key]}
      onChange={(value) => onSampling({ ...sampling, [key]: value })}
    />
  );
  return (
    <>
      <div className="space-y-1">
        {slider("temperature", t("Temperature"), 0, 2, 0.05)}
        <p className="rf-hint">{t("Low is more predictable, high is more varied.")}</p>
      </div>
      <div className="space-y-1">
        {slider("max_tokens", t("Max tokens"), 64, 32768, 64, 16384)}
        <p className="rf-hint">{t("The longest a reply may get, thinking included.")}</p>
      </div>
      <Field label={t("Reasoning")} hint={t("How long a thinking model thinks before it answers.")}>
        <RfSelect
          size="sm"
          ariaLabel={t("Reasoning")}
          value={reasoning}
          onChange={onReasoning}
          options={[
            { value: "auto", label: "Auto" },
            { value: "low", label: "Low" },
            { value: "medium", label: "Medium" },
            { value: "high", label: "High" },
          ]}
          className="w-full"
        />
      </Field>
      <details>
        <summary className="rf-label min-h-6 cursor-pointer select-none">{t("Sampling")}</summary>
        <div className="mt-3 space-y-3">
          {slider("top_p", "Top P", 0, 1, 0.05)}
          {slider("top_k", "Top K", 0, 200, 1)}
          {slider("min_p", "Min P", 0, 1, 0.01)}
          {slider("repeat_penalty", t("Repeat penalty"), 0.8, 2, 0.05)}
        </div>
      </details>
    </>
  );
}

/** One section of the panel. */
export function SettingsGroup({
  id,
  title,
  open,
  onToggle,
  children,
}: {
  id: SettingsSection;
  title: string;
  open: SettingsSection[];
  onToggle: (id: SettingsSection, open: boolean) => void;
  children: ReactNode;
}) {
  return (
    <div data-section={id}>
      <CollapsibleSection
        title={title}
        open={open.includes(id)}
        onToggle={(next) => onToggle(id, next)}
      >
        {children}
      </CollapsibleSection>
    </div>
  );
}

/** Whether the chosen model is ready, as a short badge. */
export function ReadyBadge({ title }: { title: string }) {
  const { t } = useI18n();
  return (
    <Badge tone="success" title={title}>
      <span className="h-1.5 w-1.5 rounded-full bg-current" />
      {t("Ready")}
    </Badge>
  );
}
