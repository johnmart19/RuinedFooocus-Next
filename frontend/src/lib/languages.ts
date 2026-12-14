/** "English (en)": a language code's name in the UI language, keeping the code. */
export function languageLabel(code: string, locale: string): string {
  try {
    const names = new Intl.DisplayNames([locale, "en"], { type: "language" });
    const name = names.of(code);
    if (name && name.toLowerCase() !== code.toLowerCase()) return `${name} (${code})`;
  } catch {
    /* not a code Intl knows */
  }
  return code;
}

/** Option names whose values are language codes. */
export const LANGUAGE_OPTIONS = new Set([
  "language",
  "target_language",
  "source_language",
  "style_language",
]);
