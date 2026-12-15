import { useI18n } from "@/i18n/useI18n";
import { nestUnderParents } from "@/lib/optionSections";
import { groupOptions } from "@/lib/structuredGroups";
import {
  TemplateOptionField,
  type TemplateOptionLike,
} from "@/components/templates/TemplateOptionField";
import { StructuredSummary } from "@/components/templates/VisualEditor";

/**
 * A workflow's settings as the panel lists them: ordinary fields as they are,
 * and a template's crops, curves or box layout as one summary that opens the
 * large editor. Create and the Editor use the same list.
 */
export function OptionList<
  T extends TemplateOptionLike & { targets?: Array<{ template: string; key: string }> },
>({
  options,
  value,
  onChange,
  idOf,
  source,
}: {
  options: T[];
  /** The value set for an option (undefined: the workflow's own). */
  value: (option: T) => unknown;
  onChange: (option: T, value: unknown) => void;
  idOf: (option: T) => string;
  source?: string | null;
}) {
  const { t } = useI18n();
  // A setting that depends on another follows it, set in by a line, without
  // repeating "(Prompt enhance on)".
  const nested = nestUnderParents(options);
  const items = groupOptions(nested, { crops: t("Crop regions"), curves: t("Tone curves") });
  return (
    <>
      {items.map((item) =>
        item.type === "one" ? (
          <div
            key={idOf(item.option)}
            className={item.option.depth ? "pl-3 border-l-2 border-[var(--rf-border)]" : undefined}
          >
            <TemplateOptionField
              option={item.option}
              value={value(item.option) ?? item.option.default}
              onChange={(next) => onChange(item.option, next)}
              source={source}
            />
          </div>
        ) : (
          <StructuredSummary
            key={item.group.options.map(idOf).join("|")}
            group={item.group}
            values={Object.fromEntries(item.group.options.map((o) => [o.name, value(o)]))}
            source={source}
            onChange={(next) => {
              for (const o of item.group.options) {
                if (o.name in next) onChange(o, next[o.name]);
              }
            }}
          />
        ),
      )}
    </>
  );
}
