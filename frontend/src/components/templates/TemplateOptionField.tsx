import { RfSelect } from "@/components/RfSelect";

/** One option of a ComfyUI template (a widget the template or a model node exposes). */
export interface TemplateOptionLike {
  name: string;
  label: string;
  kind: "BOOLEAN" | "INT" | "FLOAT" | "STRING" | "COMBO";
  default?: unknown;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  choices?: string[];
  info?: string | null;
  multiline?: boolean;
}

/** The control for a template option, shaped by ComfyUI's widget schema. */
export function TemplateOptionField({
  option,
  value,
  onChange,
}: {
  option: TemplateOptionLike;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  const info = option.info ? (
    <div className="text-[0.625rem] text-[var(--rf-text-dim)]">{option.info}</div>
  ) : null;
  if (option.kind === "BOOLEAN") {
    return (
      <label className="flex items-start gap-2 text-xs cursor-pointer">
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(e) => onChange(e.target.checked)}
          className="mt-0.5 accent-[var(--rf-accent)]"
        />
        <div>
          <div>{option.label}</div>
          {info}
        </div>
      </label>
    );
  }
  const label = <label className="block text-[var(--rf-text-muted)]">{option.label}</label>;
  if (option.kind === "COMBO") {
    return (
      <div className="space-y-1 text-xs">
        {label}
        <RfSelect
          size="sm"
          value={String(value ?? "")}
          onChange={(next) => onChange(next)}
          options={option.choices || []}
          className="w-full"
        />
        {info}
      </div>
    );
  }
  if (option.kind === "INT" || option.kind === "FLOAT") {
    return (
      <div className="space-y-1 text-xs">
        {label}
        <input
          type="number"
          value={Number(value ?? 0)}
          min={option.min ?? undefined}
          max={option.max ?? undefined}
          step={option.step ?? (option.kind === "INT" ? 1 : "any")}
          onChange={(e) => onChange(Number(e.target.value))}
          className="rf-input w-full px-2.5 py-1.5 text-xs"
        />
        {info}
      </div>
    );
  }
  return (
    <div className="space-y-1 text-xs">
      {label}
      {option.multiline ? (
        <textarea
          rows={4}
          value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value)}
          className="rf-input w-full px-2.5 py-1.5 text-xs resize-y"
        />
      ) : (
        <input
          type="text"
          value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value)}
          className="rf-input w-full px-2.5 py-1.5 text-xs"
        />
      )}
      {info}
    </div>
  );
}
