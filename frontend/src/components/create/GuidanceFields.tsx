import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import type { GuidanceField } from "@/api/types";
import { current, visible, type GuidanceValues } from "@/components/create/guidanceValues";

/** Renders the backend's guidance fields of one group; nothing when it has none. */
export function GuidanceFields({
  fields,
  group,
  values,
  onChange,
}: {
  fields: GuidanceField[] | undefined;
  group: GuidanceField["group"];
  values: GuidanceValues;
  onChange: (key: string, value: unknown) => void;
}) {
  const { t } = useI18n();
  const all = fields || [];
  const shown = all.filter((f) => f.group === group && visible(f, all, values));
  if (!shown.length) return null;
  const labelClass = "rf-label mb-1.5 block";
  return (
    <div className="grid grid-cols-2 gap-2" data-guidance-group={group}>
      {shown.map((field) => {
        const value = current(field, values);
        if (field.kind === "toggle") {
          return (
            <label
              key={field.key}
              className="col-span-2 flex items-center gap-1.5 cursor-pointer"
              title={field.hint ? t(field.hint) : undefined}
            >
              <input
                type="checkbox"
                checked={value === true}
                onChange={(e) => onChange(field.key, e.target.checked)}
              />
              <span>{t(field.label)}</span>
            </label>
          );
        }
        return (
          <label className="block" key={field.key} title={field.hint ? t(field.hint) : undefined}>
            <span className={labelClass}>{t(field.label)}</span>
            {field.kind === "choice" ? (
              <RfSelect
                size="sm"
                value={String(value ?? "")}
                onChange={(val) => onChange(field.key, val)}
                options={field.choices || []}
                className="w-full"
              />
            ) : field.kind === "text" ? (
              <input
                type="text"
                value={String(value ?? "")}
                onChange={(e) => onChange(field.key, e.target.value)}
                className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
              />
            ) : (
              <input
                type="number"
                min={field.minimum}
                max={field.maximum}
                step={field.step}
                placeholder={field.placeholder}
                value={value === null || value === undefined ? "" : String(value)}
                onChange={(e) =>
                  onChange(field.key, e.target.value === "" ? "" : Number(e.target.value))
                }
                className="rf-input w-full min-h-8 px-2.5 py-1 text-[0.8125rem]"
              />
            )}
          </label>
        );
      })}
    </div>
  );
}
