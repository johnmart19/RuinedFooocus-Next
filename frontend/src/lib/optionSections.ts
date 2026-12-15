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
