/** Grouping of a workflow's structured settings for the settings panel: a
 * template's crop regions edit together on one canvas, its tone curves together
 * as channels, a box layout on its own. */

export interface StructuredOption {
  name: string;
  label: string;
  kind: string;
  targets?: Array<{ template: string; key: string }>;
}

export interface StructuredGroup<T extends StructuredOption = StructuredOption> {
  kind: "crops" | "layout" | "curves";
  label: string;
  options: T[];
}

export type ListItem<T extends StructuredOption> =
  { type: "one"; option: T } | { type: "group"; group: StructuredGroup<T> };

const templateOf = (option: StructuredOption) => option.targets?.[0]?.template ?? "";

/** Options in order, with a template's crops (BOX) and curves (CURVE) gathered
 * where the first of them stood, and each layout (BOXES) as its own group. */
export function groupOptions<T extends StructuredOption>(
  options: T[],
  labels: { crops: string; curves: string },
): ListItem<T>[] {
  const items: ListItem<T>[] = [];
  const open = new Map<string, StructuredGroup<T>>();
  for (const option of options) {
    if (option.kind === "BOXES") {
      items.push({
        type: "group",
        group: { kind: "layout", label: option.label, options: [option] },
      });
      continue;
    }
    const kind = option.kind === "BOX" ? "crops" : option.kind === "CURVE" ? "curves" : null;
    if (!kind) {
      items.push({ type: "one", option });
      continue;
    }
    const key = `${kind}\u0000${templateOf(option)}`;
    const existing = open.get(key);
    if (existing) {
      existing.options.push(option);
      continue;
    }
    const group: StructuredGroup<T> = { kind, label: labels[kind], options: [option] };
    open.set(key, group);
    items.push({ type: "group", group });
  }
  // A single crop or curve keeps its own name.
  for (const item of items) {
    if (item.type === "group" && item.group.kind !== "layout" && item.group.options.length === 1) {
      item.group.label = item.group.options[0].label;
    }
  }
  return items;
}

/** A valid selection among ``count`` items: the same one if it still exists, the
 * last one after removals, the first after a reset; -1 when there are none. */
export function ensureSelection(selected: number, count: number): number {
  if (count <= 0) return -1;
  if (selected < 0) return 0;
  return Math.min(selected, count - 1);
}
