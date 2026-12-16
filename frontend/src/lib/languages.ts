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

/** Markers audio.cpp lists beside language codes: the model takes any language. */
const ANY_LANGUAGE = new Set(["auto", "multilingual"]);
const LANGUAGE_CODE = /^[a-z]{2,3}(-[a-z0-9]{2,4})?$/i;

/** A language's name alone ("Japanese"), in the UI language. */
export function languageName(code: string, locale: string): string {
  try {
    return new Intl.DisplayNames([locale, "en"], { type: "language" }).of(code) || code;
  } catch {
    return code;
  }
}

/**
 * What a model speaks, for its place in a model list: "Japanese", "English, Spanish",
 * "9 languages", "Any language", or "" when the model lists none (music, effects).
 */
export function languageSummary(
  codes: readonly string[] | undefined,
  locale: string,
  t: (text: string) => string,
): { short: string; full: string } {
  const list = codes ?? [];
  if (list.some((code) => ANY_LANGUAGE.has(code.toLowerCase()))) {
    const any = t("Any language");
    return { short: any, full: any };
  }
  const names = [
    ...new Set(list.filter((code) => LANGUAGE_CODE.test(code)).map((c) => languageName(c, locale))),
  ];
  if (!names.length) {
    // A phrase instead of codes ("80+ languages", Fish Audio S2): shown as written.
    const phrase = list.find((item) => !LANGUAGE_CODE.test(item) && /languages?/i.test(item));
    return phrase ? { short: phrase, full: phrase } : { short: "", full: "" };
  }
  const full = names.join(", ");
  const short = names.length <= 2 ? full : `${names.length} ${t("languages")}`;
  return { short, full };
}
