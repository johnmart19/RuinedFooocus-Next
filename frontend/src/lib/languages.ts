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
function languageName(code: string, locale: string): string {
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

/**
 * A model's languages for a menu. "Auto" stands for the model's own word for it ("auto",
 * or nothing sent) and is left out where the model needs the language named: Whisper
 * without one turned a Russian recording into two English words. A default the list lacks
 * ("en_us") is no Auto either: the menu names the language the model then speaks.
 */
export function languageChoices(
  option: { default?: unknown; suggestions?: string[]; finds_language?: boolean },
  auto: string,
  label: (code: string) => string,
): { value: string; label: string }[] {
  const codes = (option.suggestions ?? []).filter((code) => code !== "auto");
  const named = codes.map((code) => ({ value: code, label: label(code) }));
  if (option.finds_language === false) return named;
  if (option.default === "auto") return [{ value: "auto", label: auto }, ...named];
  const own = typeof option.default === "string" ? option.default.replaceAll("_", "-") : "";
  const listed = codes.some(
    (code) => code.replaceAll("_", "-").toLowerCase() === own.toLowerCase(),
  );
  const first = LANGUAGE_CODE.test(own) && !listed ? label(own) : auto;
  return [{ value: "", label: first }, ...named];
}

/** The menu's current value: what was chosen, else what the model starts with. */
export function languageValue(
  option: { default?: unknown; finds_language?: boolean },
  value: unknown,
): string {
  const starts = option.default === "auto" || option.finds_language === false;
  return String(value || (starts ? option.default : "") || "");
}
