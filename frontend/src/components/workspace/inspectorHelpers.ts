export const CONDITIONING_FIELDS = ["refAdapterImg", "gligenBoxes", "workflowInputs"];

export type InspectorTab = "main" | "models" | "conditioning" | "prompt";

export const CFG_LABELS: Record<string, string> = {
  "CFG-Zero*": "Cleaner first steps (CFG-Zero*)",
  TCFG: "Softer negative prompt (TCFG)",
  Mahiro: "Closer to the prompt (Mahiro)",
  APG: "Less harsh colors (APG)",
  FreSca: "Finer detail (FreSca)",
  RescaleCFG: "Less burnt at a high CFG (RescaleCFG)",
};

export const ADAPTERS: Record<string, string> = {
  none: "Off",
  photomaker: "Keep a person's face (PhotoMaker)",
  redux: "Follow a picture's look (Redux)",
};

export type EmbeddingTargetChoice = "auto" | "positive" | "negative";

export const NEGATIVE_EMBEDDING_RE =
  /^(?:(?:lazyneg|lazyhand|lazydn|easynegative|bad[-_]?prompt|bad[-_]?hands?|badhandv4|negative[-_]?hands?|neg[-_]?hands?|verybadimagenegative|negative|neg|unaesthetic)(?:[-_]?v?\d+(?:\.\d+)?)?|ng_deepnegative_v1_75t)$/i;

const escapeRegExp = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export const embeddingStem = (name: string) =>
  name
    .split(/[\\/]/)
    .pop()
    ?.replace(/\.[^/.]+$/, "") || name;

export const removeSessionToken = (text: string, token: string): string => {
  const esc = escapeRegExp(token);
  return text
    .replace(new RegExp(`^\\s*${esc}(?:\\s*,\\s*|\\s+|$)`), "")
    .replace(new RegExp(`,\\s*${esc}(?=\\s*,|\\s*$)`), "")
    .trim();
};

export const insertEmbeddingToken = (text: string, token: string): string => {
  const esc = escapeRegExp(token);
  if (new RegExp(`(?:^|[,\\s])${esc}(?:$|[,\\s])`).test(text)) return text;
  return text.trim() ? `${token}, ${text}` : token;
};
