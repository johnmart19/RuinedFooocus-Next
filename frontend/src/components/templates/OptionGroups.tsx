import type { ReactNode } from "react";
import { useI18n } from "@/i18n/useI18n";
import { nestUnderParents, nodeSections } from "@/lib/optionSections";

interface Grouped {
  name: string;
  label?: string;
  requires?: Array<{ key: string; value?: unknown }>;
  requires_all?: Array<{ key: string; value?: unknown }>;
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
 * model settings that reload), or a ComfyUI workflow's settings under a heading per
 * node.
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
  // A setting that depends on another follows it, set in by a line.
  const show = (option: T & { depth?: number }) =>
    option.depth ? (
      <div key={option.name} className="pl-3 border-l-2 border-[var(--rf-border)] space-y-2.5">
        {render(option)}
      </div>
    ) : (
      render(option)
    );
  if (groups.length < 2) {
    return (
      <>
        {nodeSections(nestUnderParents(options)).map((section, index) =>
          section.title ? (
            <div key={`${section.title}-${index}`} className="space-y-2.5 pt-1">
              <div className="border-b border-[var(--rf-border)] pb-1 text-[0.6875rem] font-semibold text-[var(--rf-text-muted)]">
                {section.title}
              </div>
              {section.items.map(show)}
            </div>
          ) : (
            section.items.map(show)
          ),
        )}
      </>
    );
  }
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
