import type { ComponentType, ReactNode } from "react";

/** Nothing here yet: what this place is for, and the next step as a button. */
export function EmptyState({
  icon: Icon,
  title,
  description,
  children,
}: {
  icon?: ComponentType<{ className?: string }>;
  title: string;
  description?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className="mx-auto flex max-w-xl flex-col items-center gap-3 px-6 py-10 text-center">
      {Icon && (
        <span className="grid h-12 w-12 place-items-center rounded-2xl bg-[var(--rf-accent-soft)] text-[var(--rf-accent-text)]">
          <Icon className="h-6 w-6" />
        </span>
      )}
      <h2 className="rf-title">{title}</h2>
      {description && <p className="text-sm text-[var(--rf-text-muted)]">{description}</p>}
      {children && <div className="flex flex-wrap justify-center gap-2 pt-1">{children}</div>}
    </div>
  );
}
