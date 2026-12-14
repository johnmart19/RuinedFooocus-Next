import type { GuidanceField } from "@/api/types";

export type GuidanceValues = Record<string, unknown>;

/** The value a field shows: the user's choice, else the backend default. */
export function current(field: GuidanceField, values: GuidanceValues): unknown {
  return field.key in values ? values[field.key] : field.default;
}

export function visible(field: GuidanceField, fields: GuidanceField[], values: GuidanceValues) {
  const rule = field.shown_when;
  if (!rule) return true;
  const other = fields.find((f) => f.key === rule.key);
  if (!other) return false;
  const value = current(other, values);
  if (rule.is) return rule.is.includes(value);
  if (rule.not) return !rule.not.includes(value);
  return true;
}

/**
 * The guidance values to send: only fields the model uses, in a shown group,
 * that the user changed. A cleared number is sent as null (Auto/Off).
 */
export function guidancePayload(
  fields: GuidanceField[],
  values: GuidanceValues,
  groups: Array<GuidanceField["group"]>,
): GuidanceValues {
  const result: GuidanceValues = {};
  for (const field of fields) {
    if (!groups.includes(field.group) || !(field.key in values)) continue;
    if (!visible(field, fields, values)) continue;
    const value = values[field.key];
    result[field.key] = field.kind === "number" && value === "" ? null : value;
  }
  return result;
}
