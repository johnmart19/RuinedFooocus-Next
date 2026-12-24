import { useEffect, useRef, type ReactNode } from "react";
import { Loader2, Play, Power, X } from "lucide-react";
import type { ChatModelItem } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { Badge } from "@/components/ui/Badge";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { Field } from "@/components/ui/Field";
import { IconButton } from "@/components/ui/IconButton";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { SAMPLING } from "@/components/chat/sampling";
import { useI18n } from "@/i18n/useI18n";

export type SettingsSection = "model" | "answers" | "pictures" | "context" | "memory" | "voice";

/** Everything about how Chat runs, beside the conversation; over it in a small window. */
export function ChatSettingsPanel({
  shown,
  onClose,
  children,
}: {
  /** The section it was opened for, brought into view. */
  shown: SettingsSection;
  onClose: () => void;
  children: ReactNode;
}) {
  const { t } = useI18n();
  const box = useRef<HTMLElement>(null);
  useEffect(() => {
    box.current?.focus();
    box.current?.querySelector(`[data-section="${shown}"]`)?.scrollIntoView({ block: "nearest" });
  }, [shown]);
  return (
    <aside
      ref={box}
      tabIndex={-1}
      aria-label={t("Chat settings")}
      onKeyDown={(event) => {
        if (event.key !== "Escape" || event.defaultPrevented) return;
        event.preventDefault();
        onClose();
      }}
      className="absolute inset-y-0 right-0 z-30 flex w-[22rem] max-w-full shrink-0 flex-col border-l border-[var(--rf-border)] bg-[var(--rf-bg-elevated)] shadow-2xl outline-none lg:static lg:shadow-none"
    >
      <div className="flex items-center justify-between gap-2 border-b border-[var(--rf-border)] py-2 pl-4 pr-2">
        <h2 className="rf-heading">{t("Chat settings")}</h2>
        <IconButton icon={X} label={t("Close")} onClick={onClose} />
      </div>
      <div className="flex-1 space-y-2 overflow-y-auto p-3">{children}</div>
    </aside>
  );
}

/** The model's state, its helper files, and loading or unloading it. */
export function ModelSettings({
  name,
  state,
  notes,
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
  drafter,
  onDrafter,
  measuring,
  onMeasure,
}: {
  name: string;
  state: ReactNode;
  /** The runtime, and what is special about the loaded model. */
  notes: string[];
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
  drafter: string;
  onDrafter: (value: string) => void;
  measuring: boolean;
  onMeasure: () => void;
}) {
  const { t } = useI18n();
  const drafters = model?.drafters ?? [];
  const drafterName = (value: string) => (value === "Built-in" ? t("Built-in MTP") : value);
  const [tuned, depth] = drafter.split("@");
  if (!name) return <p className="rf-hint">{t("No chat model is installed yet")}</p>;
  return (
    <>
      <div className="space-y-1">
        <p className="text-[0.8125rem] font-medium [overflow-wrap:anywhere]">{name}</p>
        <div className="text-[0.8125rem] text-[var(--rf-text-muted)]">{state}</div>
        <p className="rf-hint">{notes.join(" · ")}</p>
      </div>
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
              { value: "Auto", label: t("Projector: Auto") },
              { value: "None", label: t("No vision projector") },
              ...projectors.map((file) => ({
                value: file,
                // The projector named for the selected model (dropped in by hand).
                label:
                  model?.suggested_projector === file
                    ? t("{name} · matches this model", { name: file })
                    : file,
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
                label: t("Drafter: Auto ({name})", { name: model?.drafter ?? t("none") }),
              },
              { value: "None", label: t("No drafter") },
              ...drafters.map((value) => ({ value, label: drafterName(value) })),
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
      <details className="space-y-3">
        <summary className="rf-label min-h-6 cursor-pointer select-none">{t("Sampling")}</summary>
        {slider("top_p", "Top P", 0, 1, 0.05)}
        {slider("top_k", "Top K", 0, 200, 1)}
        {slider("min_p", "Min P", 0, 1, 0.01)}
        {slider("repeat_penalty", t("Repeat penalty"), 0.8, 2, 0.05)}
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
