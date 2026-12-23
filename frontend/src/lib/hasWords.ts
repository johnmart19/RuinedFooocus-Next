/** Whether these texts hold every word searched for, in any order and in any script. The
 * one rule of every search box that filters a list on the page. */
export function hasWords(query: string, ...texts: Array<string | null | undefined>): boolean {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return true;
  const text = texts.filter(Boolean).join("\n").toLowerCase();
  return words.every((word) => text.includes(word));
}
