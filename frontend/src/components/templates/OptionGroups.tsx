import type { ReactNode } from "react";
import { useI18n } from "@/i18n/useI18n";

interface Grouped {
  targets?: Array<{ template: string; key: string }>;
}

// audio.cpp's option groups, in the order shown, with what changing them does.
const GROUPS: Record<string, { title: string; hint?: string }> = {
  audiocpp: { title: "This run" },
  audiocpp_adapters: { title: "Adapter" },
  audiocpp_session: {
    title: "Model settings",
    hint: "Changing these reloads the model before the next run.",
  },
};

/**
 * Lists controls under a heading per audio.cpp group (per-run settings, adapter,
 * model settings that reload). Other engines' controls are listed as they are.
 */
export function OptionGroups<T extends Grouped>({
  options,
  render,
}: {
  options: T[];
  render: (option: T) => ReactNode;
}) {
  const { t } = useI18n();
  const groupOf = (option: T) => option.targets?.[0]?.template ?? "";
  const groups = Object.keys(GROUPS).filter((group) => options.some((o) => groupOf(o) === group));
  if (groups.length < 2) return <>{options.map(render)}</>;
  const rest = options.filter((o) => !(groupOf(o) in GROUPS));
  return (
    <>
      {rest.map(render)}
      {groups.map((group) => (
        <div key={group} className="space-y-2.5 pt-1">
          <div className="border-b border-[var(--rf-border)] pb-1">
            <div className="text-[0.6875rem] font-semibold text-[var(--rf-text-muted)]">
              {t(GROUPS[group].title)}
            </div>
            {GROUPS[group].hint && (
              <div className="text-[0.625rem] text-[var(--rf-text-dim)]">
                {t(GROUPS[group].hint as string)}
              </div>
            )}
          </div>
          {options.filter((o) => groupOf(o) === group).map(render)}
        </div>
      ))}
    </>
  );
}
