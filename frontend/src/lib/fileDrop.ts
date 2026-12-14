/** Whether a file matches an `<input accept>` list (".png,image/*,audio/wav"). An
 * empty list takes anything. */
export function acceptsFile(accept: string, file: { name: string; type: string }): boolean {
  const rules = accept
    .split(",")
    .map((rule) => rule.trim().toLowerCase())
    .filter(Boolean);
  if (!rules.length) return true;
  const name = file.name.toLowerCase();
  const type = (file.type || "").toLowerCase();
  return rules.some((rule) => {
    if (rule.startsWith(".")) return name.endsWith(rule);
    if (rule.endsWith("/*")) return type.startsWith(rule.slice(0, -1));
    return type === rule;
  });
}

/** Whether a drag carries files (not text or a link dragged inside the page). */
export function carriesFiles(types: readonly string[] | undefined): boolean {
  return Boolean(types && Array.from(types).includes("Files"));
}
