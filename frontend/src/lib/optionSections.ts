interface Labelled {
  label?: string;
}

/**
 * ComfyUI settings of one node read "Node: setting" ("Ideogram 4.6 Snapback: blur").
 * Two or more from the same node are listed under the node's name with their own
 * short labels; a node with one setting keeps its full label.
 */
export function nodeSections<T extends Labelled>(
  options: T[],
): Array<{ title: string; items: T[] }> {
  const prefix = (option: T) => {
    const label = option.label || "";
    const at = label.indexOf(": ");
    return at > 0 ? label.slice(0, at) : "";
  };
  const counts = new Map<string, number>();
  for (const option of options) counts.set(prefix(option), (counts.get(prefix(option)) || 0) + 1);
  const sections: Array<{ title: string; items: T[] }> = [];
  for (const option of options) {
    const title = prefix(option);
    const grouped = title !== "" && (counts.get(title) || 0) > 1;
    const short = grouped ? (option.label || "").slice(title.length + 2) : option.label || "";
    const item = grouped
      ? { ...option, label: short.charAt(0).toUpperCase() + short.slice(1) }
      : option;
    const last = sections[sections.length - 1];
    const key = grouped ? title : "";
    if (last && last.title === key) last.items.push(item);
    else sections.push({ title: key, items: [item] });
  }
  return sections;
}

interface Gated {
  name: string;
  label?: string;
  requires?: Array<{ key: string; value?: unknown }>;
  requires_all?: Array<{ key: string; value?: unknown }>;
}

/** "Llm max token (Prompt enhance on)": the switch it depends on, in its name. */
const STATE_SUFFIX = /\s*\([^()]+ (on|off)\)$/i;

/**
 * Settings that only apply while another setting has a value ("Max tokens" while
 * "Prompt enhance" is on) follow that setting, one level in (``depth``: 1), and
 * lose the "(Prompt enhance on)" their name repeats. Order is otherwise kept.
 */
export function nestUnderParents<T extends Gated>(options: T[]): Array<T & { depth: number }> {
  const names = new Set(options.map((option) => option.name));
  const parentOf = (option: T) => {
    const gates = [...(option.requires_all || []), ...(option.requires || [])];
    return gates.map((gate) => gate.key).find((key) => key !== option.name && names.has(key));
  };
  const children = new Map<string, T[]>();
  const roots: T[] = [];
  for (const option of options) {
    const parent = parentOf(option);
    if (parent) children.set(parent, [...(children.get(parent) || []), option]);
    else roots.push(option);
  }
  const out: Array<T & { depth: number }> = [];
  const placed = new Set<string>();
  const place = (option: T, depth: number) => {
    if (placed.has(option.name)) return;
    placed.add(option.name);
    const label = depth > 0 && option.label ? option.label.replace(STATE_SUFFIX, "") : option.label;
    out.push({ ...option, label, depth: Math.min(depth, 1) });
    for (const child of children.get(option.name) || []) place(child, depth + 1);
  };
  for (const option of roots) place(option, 0);
  // A cycle of conditions has no root: list what is left as it came.
  for (const option of options) place(option, 0);
  return out;
}
