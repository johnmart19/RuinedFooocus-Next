import { useRef, useState, type ComponentProps, type ReactNode } from "react";
import { Check } from "lucide-react";
import { RfSelect } from "@/components/RfSelect";

/** A named control of an Editor tool: its name on the left, or above it when `stacked`. */
export function ToolField({
  label,
  hint,
  stacked = false,
  width = "w-40",
  children,
}: {
  label: string;
  hint?: ReactNode;
  stacked?: boolean;
  /** Tailwind width of the control beside its name. */
  width?: string;
  children: ReactNode;
}) {
  return (
    <div className="space-y-1">
      <label
        className={stacked ? "block space-y-1" : "flex min-h-8 items-center justify-between gap-3"}
      >
        <span className={stacked ? "rf-label block" : "rf-label min-w-0"}>{label}</span>
        <span className={stacked ? "block" : `${width} shrink-0`}>{children}</span>
      </label>
      {hint && <p className="rf-hint">{hint}</p>}
    </div>
  );
}

/** A choice of an Editor tool, with its name above it. */
export function ToolSelect({
  label,
  hint,
  ...select
}: { label: string; hint?: ReactNode } & Omit<
  ComponentProps<typeof RfSelect>,
  "size" | "className" | "ariaLabel"
>) {
  return (
    <ToolField label={label} hint={hint} stacked>
      <RfSelect {...select} size="sm" ariaLabel={label} className="w-full" />
    </ToolField>
  );
}

/** A number of an Editor tool. What is typed stays as typed until the field is left; only
 * values inside the limits are passed on. */
export function ToolNumber({
  label,
  hint,
  value,
  onChange,
  stacked = false,
  min,
  max,
  step,
}: {
  label: string;
  hint?: ReactNode;
  value: number;
  onChange: (value: number) => void;
  stacked?: boolean;
  min: number;
  max: number;
  step?: number;
}) {
  const [typed, setTyped] = useState<string | null>(null);
  return (
    <ToolField label={label} hint={hint} stacked={stacked} width="w-24">
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        value={typed ?? value}
        onChange={(e) => {
          setTyped(e.target.value);
          const next = Number(e.target.value);
          if (e.target.value !== "" && Number.isFinite(next)) {
            onChange(Math.min(max, Math.max(min, next)));
          }
        }}
        onBlur={() => setTyped(null)}
        className="rf-input h-8 w-full px-2 text-xs tabular-nums"
      />
    </ToolField>
  );
}

/** A slider of an Editor tool, with its value beside the name. */
export function ToolSlider({
  label,
  hint,
  value,
  shown,
  onChange,
  ...limits
}: {
  label: string;
  hint?: ReactNode;
  value: number;
  /** The value in words, when the bare number is not it ("Auto", "12°"). */
  shown?: string;
  onChange: (value: number) => void;
  min: number;
  max: number;
  step?: number;
}) {
  return (
    <div className="space-y-1">
      <label className="block">
        <span className="flex items-center justify-between gap-2">
          <span className="rf-label">{label}</span>
          <span className="text-xs tabular-nums">{shown ?? value}</span>
        </span>
        <input
          type="range"
          {...limits}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          className="h-6 w-full cursor-pointer"
        />
      </label>
      {hint && <p className="rf-hint">{hint}</p>}
    </div>
  );
}

/** An on/off setting of an Editor tool. */
export function ToolCheck({
  label,
  hint,
  checked,
  onChange,
}: {
  label: string;
  hint?: ReactNode;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className="flex min-h-6 cursor-pointer items-start gap-2">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="mt-0.5 h-4 w-4 shrink-0"
      />
      <span>
        <span className="rf-label block">{label}</span>
        {hint && <span className="rf-hint block">{hint}</span>}
      </span>
    </label>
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
  // A half-typed color ("#FF") would fail the run: only whole ones are passed on.
  const [typed, setTyped] = useState<string | null>(null);
  const whole = (text: string) => /^#[0-9a-f]{6}$/i.test(text);
  return (
    <ToolField label={label}>
      <span className="flex items-center gap-1.5">
        <input
          type="color"
          aria-label={label}
          value={whole(value) ? value : "#ffffff"}
          onChange={(e) => onChange(e.target.value)}
          className="h-8 w-10 shrink-0 cursor-pointer rounded border border-[var(--rf-border)] bg-transparent"
        />
        <input
          type="text"
          aria-label={label}
          value={typed ?? value}
          onChange={(e) => {
            setTyped(e.target.value);
            if (whole(e.target.value)) onChange(e.target.value);
          }}
          onBlur={() => setTyped(null)}
          className="rf-input h-8 min-w-0 flex-1 px-2 text-xs"
        />
      </span>
    </ToolField>
  );
}

/** One of a few choices shown side by side, or a side that is on or off. */
export function ToolToggle({
  pressed,
  onClick,
  title,
  className = "",
  children,
}: {
  pressed: boolean;
  onClick: () => void;
  title?: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      title={title}
      onClick={onClick}
      className={`min-h-8 cursor-pointer rounded-lg border px-2 py-1.5 text-xs transition-colors ${
        pressed
          ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)] font-medium text-[var(--rf-accent-text)]"
          : "border-[var(--rf-border-strong)] bg-[var(--rf-bg-input)] hover:border-[var(--rf-text-dim)]"
      } ${className}`}
    >
      {children}
    </button>
  );
}

/** One step of a task. The number shows the order; a finished step has a check mark. */
export function ToolStep({
  n,
  title,
  done = false,
  children,
}: {
  n?: number;
  title: string;
  done?: boolean;
  children?: ReactNode;
}) {
  return (
    <section className="space-y-2">
      <h3 className="rf-heading flex items-center gap-2">
        {n !== undefined && (
          <span
            className={`grid h-5 w-5 shrink-0 place-items-center rounded-full text-xs tabular-nums ${
              done
                ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent-text)]"
                : "bg-[var(--rf-bg-selected)] text-[var(--rf-text)]"
            }`}
          >
            {done ? <Check className="h-3.5 w-3.5" /> : n}
          </span>
        )}
        {title}
      </h3>
      {children}
    </section>
  );
}

/** A button that asks for a file. */
export function UploadButton({
  accept,
  onFile,
  className,
  title,
  children,
}: {
  accept: string;
  onFile: (file: File) => void;
  className: string;
  title?: string;
  children: ReactNode;
}) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <button
        type="button"
        title={title}
        onClick={() => input.current?.click()}
        className={className}
      >
        {children}
      </button>
      <input
        ref={input}
        type="file"
        accept={accept}
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          // Cleared, so choosing the same file again counts too.
          e.target.value = "";
          if (file) onFile(file);
        }}
      />
    </>
  );
}
