import type { ReactNode } from "react";

/** A labelled control: the name above it, help below it. */
export function Field({
  label,
  hint,
  aside,
  children,
}: {
  label: string;
  hint?: ReactNode;
  /** Right of the name: a reset button, the current value. */
  aside?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <span className="rf-label">{label}</span>
        {aside}
      </div>
      {children}
      {hint && <p className="rf-hint">{hint}</p>}
    </div>
  );
}
