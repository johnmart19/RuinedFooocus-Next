import type { ReactNode } from "react";

/** A named control of an Editor tool. */
export function ToolField({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="flex items-center justify-between gap-2">
      <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{label}</span>
      <span className="w-40 shrink-0">{children}</span>
    </label>
  );
}

/** A number of an Editor tool, with its name. */
export function ToolNumber({
  label,
  value,
  onChange,
  ...limits
}: {
  label: string;
  value: number;
  onChange: (value: number) => void;
  min: number;
  max: number;
  step?: number;
}) {
  return (
    <ToolField label={label}>
      <input
        type="number"
        {...limits}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="rf-input w-full px-2 py-1"
      />
    </ToolField>
  );
}

/** A color, picked by eye or typed. */
export function ToolColor({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
}) {
  return (
    <ToolField label={label}>
      <span className="flex items-center gap-1.5">
        <input
          type="color"
          aria-label={label}
          value={/^#[0-9a-f]{6}$/i.test(value) ? value : "#ffffff"}
          onChange={(e) => onChange(e.target.value)}
          className="h-7 w-10 shrink-0 cursor-pointer rounded border border-[var(--rf-border)] bg-transparent"
        />
        <input
          type="text"
          aria-label={label}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className="rf-input min-w-0 flex-1 px-2 py-1"
        />
      </span>
    </ToolField>
  );
}
