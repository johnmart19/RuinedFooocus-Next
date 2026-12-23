import type { ReactNode } from "react";

/** Rarely used settings as one list with lines between them, instead of a box for each. */
export function SettingsList({ children }: { children: ReactNode }) {
  return (
    <div className="-mx-3 first:-mt-3 [&:first-child>.rf-panel:first-child]:!border-t-0 [&>.rf-panel]:!rounded-none [&>.rf-panel]:!border-x-0 [&>.rf-panel]:!border-b-0 [&>.rf-panel]:!bg-transparent [&>.rf-panel]:py-1">
      {children}
    </div>
  );
}
