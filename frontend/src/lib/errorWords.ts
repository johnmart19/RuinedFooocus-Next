/** Sentences of the server that hold a name or a number (core/preparation.py,
 * comfy_templates.py, component_candidates.py): the page gets them filled in, and finds the values again here. */
export const FILLED_SENTENCES = [
  "{host} no longer has this file (HTTP {status}). The link may have moved: check for an app update, or download the file yourself into its model folder.",
  "{host} is limiting downloads (HTTP 429). Wait a few minutes, then retry.",
  "{host} had an error (HTTP {status}). Retry later.",
  "{host} refused this file (HTTP {status}).",
  "Offline mode: downloads need a connection ({name}).",
  "{name}: {needed} GB needed, {free} GB free.",
  "Free for it now: {amount} GB.",
  "{name} is chosen for this model but not installed. Install it, or set this part to Automatic.",
  "{name} does not fit this model ({part}).",
  "It is a {kind} text encoder; this model reads {needed}.",
  "It works with {count} latent channels; this model has {needed}.",
  "It is another kind of VAE ({kind}); this model needs {needed}.",
];

const patterns = FILLED_SENTENCES.map((sentence) => {
  const names: string[] = [];
  const source = sentence
    .split(/(\{\w+\})/)
    .map((part) => {
      if (!/^\{\w+\}$/.test(part)) return part.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      names.push(part);
      return "(.+)";
    })
    .join("");
  return { sentence, names, pattern: new RegExp(`^${source}$`) };
});

function line(t: (text: string) => string, text: string): string {
  const whole = t(text);
  if (whole !== text) return whole;
  for (const { sentence, names, pattern } of patterns) {
    const found = pattern.exec(text);
    if (!found) continue;
    return names.reduce((said, name, n) => said.replaceAll(name, () => found[n + 1]), t(sentence));
  }
  return text;
}

/** A failure in the page's language. The server answers with a sentence it knows how to say
 * in every language, and what else is known on the lines after it (a file, a size, an
 * engine's own words); a line without a translation stays as it is. */
export function errorWords(t: (text: string) => string, text: string): string {
  const whole = t(text);
  return whole !== text
    ? whole
    : text
        .split("\n")
        .map((part) => line(t, part))
        .join("\n");
}
