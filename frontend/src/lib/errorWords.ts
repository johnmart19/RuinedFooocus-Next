/** A failure in the page's language. The server answers with a fixed sentence it knows how to
 * say in every language, and what else is known on the lines after it (a file, a size, an
 * engine's own words), which stay as they are. */
export function errorWords(t: (text: string) => string, text: string): string {
  const whole = t(text);
  const end = text.indexOf("\n");
  if (whole !== text || end < 0) return whole;
  return `${t(text.slice(0, end))}\n${text.slice(end + 1)}`;
}
