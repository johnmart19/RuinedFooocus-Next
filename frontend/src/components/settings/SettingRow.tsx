import { useEffect, useId, useState } from "react";
import type { ComponentType, ReactNode } from "react";
import { Info } from "lucide-react";
import { Badge } from "@/components/ui/Badge";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { useI18n } from "@/i18n/useI18n";
import { isRevealFor, REVEAL_FIELD } from "@/lib/revealField";
import { splitHint } from "@/lib/settingHint";

/** When a saved change starts to work, if not at once. */
export type Applies = "restart" | "start" | "chat" | "image";

export function AppliesBadge({ when }: { when: Applies }) {
  const { t } = useI18n();
  const text = {
    restart: t("After a restart"),
    start: t("At the next start"),
    chat: t("When the chat model loads"),
    image: t("From the next image"),
  }[when];
  return <Badge title={t("When a change here starts to work")}>{text}</Badge>;
}

/** What a setting does: its first sentence; the (i) shows the rest. */
function Hint({ children, whole }: { children: ReactNode; whole?: boolean }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const { first, rest } =
    typeof children === "string" && !whole ? splitHint(children) : { first: children, rest: "" };
  return (
    <span className="rf-hint mt-0.5 block max-w-2xl">
      {first}
      {rest && (
        // Not a button: a search result puts the focus on a row's first button or field.
        <details open={open} className="inline">
          <summary
            aria-label={t("Details")}
            title={open ? undefined : rest}
            // Inside a switch's label: only the text opens, the switch stays.
            onClick={(event) => {
              event.preventDefault();
              setOpen(!open);
            }}
            className="-my-1 ml-0.5 inline-grid h-6 w-6 cursor-pointer place-items-center rounded-md align-middle before:!hidden hover:bg-[var(--rf-bg-hover)] hover:text-[var(--rf-text)]"
          >
            <Info className="h-3.5 w-3.5" />
          </summary>
          {rest}
        </details>
      )}
    </span>
  );
}

/** Settings that belong together: a heading, then one row each. */
export function SettingGroup({
  title,
  icon: Icon,
  description,
  applies,
  action,
  section,
  children,
}: {
  /** Left out when the page title says enough. */
  title?: string;
  icon?: ComponentType<{ className?: string }>;
  description?: ReactNode;
  applies?: Applies;
  action?: ReactNode;
  /** The value of data-section. */
  section?: string;
  children?: ReactNode;
}) {
  return (
    <section
      className={`rf-panel rounded-xl px-4 pb-1 ${title ? "pt-3" : "pt-1"}`}
      data-section={section}
    >
      {title && (
        <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-2 pb-1">
          <div className="min-w-0 flex-1 basis-64">
            <div className="flex flex-wrap items-center gap-2">
              {Icon && <Icon className="h-4 w-4 shrink-0 text-[var(--rf-text-muted)]" />}
              <h2 className="rf-heading">{title}</h2>
              {applies && <AppliesBadge when={applies} />}
            </div>
            {description && <p className="rf-hint mt-0.5 max-w-2xl">{description}</p>}
          </div>
          {action}
        </div>
      )}
      <div className="divide-y divide-[var(--rf-border)]">{children}</div>
    </section>
  );
}

/** Rarely used settings: closed until opened, or until the search asks for one inside. */
export function SettingFold({
  title,
  summary,
  description,
  applies,
  fields,
  children,
}: {
  title: string;
  /** What is chosen inside, seen while closed. */
  summary?: string;
  description?: ReactNode;
  applies?: Applies;
  /** Settings inside, by their saved name. */
  fields?: readonly string[];
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const names = fields?.join(" ") ?? "";
  useEffect(() => {
    const reveal = (event: Event) => {
      if (isRevealFor(event, names.split(" "))) setOpen(true);
    };
    window.addEventListener(REVEAL_FIELD, reveal);
    return () => window.removeEventListener(REVEAL_FIELD, reveal);
  }, [names]);
  return (
    <CollapsibleSection title={title} subtitle={summary} open={open} onToggle={setOpen}>
      {(description || applies) && (
        <div className="flex flex-wrap items-center gap-2 px-1">
          {applies && <AppliesBadge when={applies} />}
          {description && <p className="rf-hint max-w-2xl">{description}</p>}
        </div>
      )}
      <div className="divide-y divide-[var(--rf-border)] px-1">{children}</div>
    </CollapsibleSection>
  );
}

/** One setting: its name and one sentence on the left, the control on the right. */
export function SettingRow({
  label,
  hint,
  field,
  applies,
  aside,
  wide = false,
  fit = false,
  children,
}: {
  label: ReactNode;
  hint?: ReactNode;
  /** The setting's saved name: the search finds the row by it. */
  field?: string;
  applies?: Applies;
  /** Beside the name: a state. */
  aside?: ReactNode;
  /** The control goes below the text and takes the whole width. */
  wide?: boolean;
  /** The control keeps its own width (buttons). */
  fit?: boolean;
  children?: ReactNode;
}) {
  return (
    <div
      data-rf-field={field}
      className={
        wide ? "space-y-2 py-3" : "flex flex-wrap items-center justify-between gap-x-6 gap-y-2 py-3"
      }
    >
      <div className={wide ? "" : "min-w-0 flex-1 basis-60"}>
        <div className="flex flex-wrap items-center gap-2">
          <span className="rf-label !text-[var(--rf-text)]">{label}</span>
          {applies && <AppliesBadge when={applies} />}
          {aside}
        </div>
        {hint && <Hint>{hint}</Hint>}
      </div>
      {children && <div className={wide || fit ? "" : "w-64 max-w-full shrink-0"}>{children}</div>}
    </div>
  );
}

/** A setting that is on or off. A click anywhere on the row changes it. */
export function SettingToggle({
  label,
  hint,
  field,
  applies,
  checked,
  disabled,
  onChange,
}: {
  label: string;
  hint?: ReactNode;
  field?: string;
  applies?: Applies;
  checked: boolean;
  disabled?: boolean;
  onChange: (next: boolean) => void;
}) {
  const id = useId();
  return (
    <label
      data-rf-field={field}
      className={`flex items-center justify-between gap-6 py-3 ${disabled ? "" : "cursor-pointer"}`}
    >
      <span className="min-w-0 flex-1">
        <span className="flex flex-wrap items-center gap-2">
          {/* The hint keeps its full contrast: it says why the switch is off limits. */}
          <span
            id={id}
            className={`rf-label !text-[var(--rf-text)] ${disabled ? "opacity-70" : ""}`}
          >
            {label}
          </span>
          {applies && <AppliesBadge when={applies} />}
        </span>
        {/* Off limits, the whole text shows: it says why. */}
        {hint && <Hint whole={disabled}>{hint}</Hint>}
      </span>
      {/* index.css sizes every checkbox, so the switch needs the important marks. */}
      <input
        type="checkbox"
        role="switch"
        aria-labelledby={id}
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.target.checked)}
        className="relative !h-5 !w-9 shrink-0 cursor-pointer appearance-none rounded-full border border-[var(--rf-edge)] bg-[var(--rf-bg-input)] transition-colors before:absolute before:left-0.5 before:top-1/2 before:h-3.5 before:w-3.5 before:-translate-y-1/2 before:rounded-full before:bg-[var(--rf-text-muted)] before:transition-transform before:content-[''] checked:border-[var(--rf-accent-fill)] checked:bg-[var(--rf-accent-fill)] checked:before:translate-x-4 checked:before:bg-[var(--rf-on-accent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--rf-accent)] disabled:cursor-not-allowed disabled:opacity-60"
      />
    </label>
  );
}

/** A number that is saved when you leave the field or press Enter, not at every digit. */
export function NumberField({
  label,
  value,
  min,
  max,
  step,
  unit,
  placeholder,
  onCommit,
  onClear,
  className = "",
}: {
  label: string;
  /** null shows the placeholder (automatic). */
  value: number | null;
  min?: number;
  max?: number;
  step?: number;
  unit?: string;
  placeholder?: string;
  onCommit: (value: number) => void;
  /** An emptied field means "automatic"; without it the old value comes back. */
  onClear?: () => void;
  className?: string;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => {
    if (draft === null) return;
    setDraft(null);
    if (!draft.trim()) {
      if (value !== null) onClear?.();
      return;
    }
    const typed = Number(draft);
    if (!Number.isFinite(typed)) return;
    const next = Math.min(max ?? Infinity, Math.max(min ?? -Infinity, typed));
    if (next !== value) onCommit(next);
  };
  return (
    <div className={`flex items-center gap-2 ${className}`}>
      <input
        type="number"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={draft ?? value ?? ""}
        placeholder={placeholder}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === "Enter") commit();
        }}
        className="rf-input h-8 w-full min-w-0 px-2.5 text-[0.8125rem]"
      />
      {unit && <span className="rf-hint shrink-0">{unit}</span>}
    </div>
  );
}

/** Text that is saved when you leave the field, and only when it changed. */
export function TextField({
  label,
  value,
  placeholder,
  mono,
  onCommit,
}: {
  label: string;
  value: string;
  placeholder?: string;
  mono?: boolean;
  onCommit: (value: string) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => {
    if (draft === null) return;
    setDraft(null);
    if (draft.trim() !== value) onCommit(draft.trim());
  };
  return (
    <input
      type="text"
      aria-label={label}
      value={draft ?? value}
      placeholder={placeholder}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") commit();
      }}
      className={`rf-input h-8 w-full px-2.5 text-[0.8125rem] ${mono ? "font-mono" : ""}`}
    />
  );
}
