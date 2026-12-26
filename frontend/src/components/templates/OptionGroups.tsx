import type { ReactNode } from "react";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { SettingsList } from "@/components/workspace/SettingsList";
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

/** From this many settings on, each part of a workflow is closed until it is asked for: a 3D
 * workflow brings about 70. */
const MANY = 12;

/**
 * Lists controls under a heading per audio.cpp group (per-run settings, adapter,
 * model settings that reload), or a ComfyUI workflow's settings under a heading per
 * node.
 */
export function OptionGroups<T extends Grouped>({
  options,
  render,
  isSet,
}: {
  options: T[];
  render: (option: T) => ReactNode;
  /** Whether the user changed it: a closed part shows how many it holds. */
  isSet?: (option: T) => boolean;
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
    const sections = nodeSections(nestUnderParents(options));
    if (options.length > MANY) {
      // A node's only setting ("Smooth shading: crease angle") waits with the others of its kind.
      const single = sections.filter((section) => !section.title).flatMap(({ items }) => items);
      const ofNode = (option: T) => (option.label ?? "").includes(": ");
      const parts = new Map<string, typeof single>();
      for (const { title, items } of sections)
        if (title) parts.set(title, [...(parts.get(title) ?? []), ...items]);
      const others = single.filter(ofNode);
      if (others.length) parts.set("Other settings", others);
      return (
        <>
          {single.filter((option) => !ofNode(option)).map(show)}
          <SettingsList>
            {[...parts].map(([title, items]) => {
              const changed = isSet ? items.filter(isSet).length : 0;
              return (
                <CollapsibleSection
                  key={title}
                  title={t(title)}
                  badgeCount={changed}
                  defaultOpen={changed > 0}
                >
                  {items.map(show)}
                </CollapsibleSection>
              );
            })}
          </SettingsList>
        </>
      );
    }
    return (
      <>
        {sections.map((section, index) =>
          section.title ? (
            <div key={`${section.title}-${index}`} className="space-y-2.5 pt-1">
              <div className="border-b border-[var(--rf-border)] pb-1 rf-heading">
                {t(section.title)}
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
            <div className="rf-heading">{t(GROUPS[group].title)}</div>
            {GROUPS[group].hint && (
              <div className="text-xs text-[var(--rf-text-dim)]">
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
