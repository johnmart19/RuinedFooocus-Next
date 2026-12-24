import type { ReactNode } from "react";
import { useAppStore } from "@/stores/useAppStore";

/** The top of a page: what it is, one line about it, its actions, then its toolbar. */
export function PageHeader({
  title,
  description,
  count,
  actions,
  children,
}: {
  title: string;
  description?: ReactNode;
  count?: number;
  actions?: ReactNode;
  children?: ReactNode;
}) {
  const locale = useAppStore((s) => s.locale);
  return (
    <header className="space-y-3 border-b border-[var(--rf-border)] px-4 py-3">
      <div
        className={`flex flex-wrap justify-between gap-x-4 gap-y-2 ${
          description ? "items-start" : "items-center"
        }`}
      >
        <div className="min-w-0">
          <h1 className="rf-title">
            {title}
            {count !== undefined && (
              <span className="ml-2 text-sm font-normal text-[var(--rf-text-dim)]">
                {count.toLocaleString(locale)}
              </span>
            )}
          </h1>
          {description && <p className="rf-hint mt-0.5 max-w-3xl">{description}</p>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </div>
      {children && <div className="flex flex-wrap items-center gap-2">{children}</div>}
    </header>
  );
}
