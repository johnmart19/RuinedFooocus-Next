/** A LoRA's trigger words in a prompt: a phrase is one or more comma-separated tags. */

/** Text without the backslashes that keep brackets from meaning emphasis. */
const unescaped = (text: string): string => text.replace(/\\([()])/g, "$1");

const tagsOf = (phrase: string): string[] =>
  unescaped(phrase)
    .split(",")
    .map((tag) => tag.trim())
    .filter(Boolean);

/** A prompt tag without its weight, for comparing: "(Hanfu:1.2)" is "hanfu". */
const plain = (tag: string): string =>
  unescaped(tag)
    .trim()
    .replace(/^[([{]+|[)\]}]+$/g, "")
    .replace(/:\s*-?[\d.]+$/, "")
    .trim()
    .toLowerCase();

/** Whether the prompt has this tag, on its own or inside a sentence. */
const hasTag = (prompt: string, tag: string): boolean => {
  const text = unescaped(prompt).toLowerCase();
  const word = tag.toLowerCase();
  for (let at = text.indexOf(word); at >= 0; at = text.indexOf(word, at + 1)) {
    const joined = (char: string | undefined) => Boolean(char && /[\p{L}\p{N}_]/u.test(char));
    if (!joined(text[at - 1]) && !joined(text[at + word.length])) return true;
  }
  return false;
};

export const hasTriggerWords = (prompt: string, phrase: string): boolean =>
  tagsOf(phrase).every((tag) => hasTag(prompt, tag));

/** The prompt with the phrase's missing tags in front. */
export const addTriggerWords = (prompt: string, phrase: string): string => {
  const missing = tagsOf(phrase)
    .filter((tag) => !hasTag(prompt, tag))
    .map((tag) => tag.replace(/[()]/g, "\\$&"));
  if (!missing.length) return prompt;
  return prompt.trim() ? `${missing.join(", ")}, ${prompt.trimStart()}` : missing.join(", ");
};

/** The prompt without the phrase's tags. Words inside a sentence stay. */
export const removeTriggerWords = (prompt: string, phrase: string): string => {
  const gone = new Set(tagsOf(phrase).map(plain));
  if (!prompt.split(/[,\n]/).some((tag) => gone.has(plain(tag)))) return prompt;
  return prompt
    .split("\n")
    .map((line) =>
      line
        .split(",")
        .filter((tag) => !gone.has(plain(tag)))
        .join(",")
        .trim(),
    )
    .join("\n");
};
