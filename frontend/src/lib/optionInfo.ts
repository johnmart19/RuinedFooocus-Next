/** Sentences for the command line or the runtime's internals, and limits and
 * defaults the control already shows: kept in the tooltip, not shown inline. */
const TECHNICAL =
  /\bCLI\b|--[a-z]|\bprecedence:|^\s*default\b|\bdefaults? (?:to|is)\b|must be (?:finite|positive|non-?negative|in \()|\bstreaming mode\b|\bJSON\b/i;

/** Names and help that a workflow's or a voice package's author wrote for developers, in
 * plain words. The original help stays in the tooltip. */
const PLAIN: Record<string, string> = {
  "Create Video: codec": "Video codec",
  "VSR Decode: detail": "Added detail",
  "Model Sampling SD3: shift": "Sampling shift",
  "Output chroma subsampling": "Color detail (chroma)",
  "Built-in voice ID.": "Who speaks.",
  "Must match the first voice in a blend.":
    "The language of the text. Choose a voice that speaks it.",
  "Speech speed multiplier; default 1.0.": "1 is the normal speed; higher is faster.",
  "Transcription instruction; empty uses the upstream diarization prompt.":
    "What to write down. Leave it empty for a transcript with speakers.",
  "Validation occurs after conversion to 10-ms frames; metadata bounds describe intended settings.":
    "Shorter sounds do not count as speech.",
  "Maximum generated transcript tokens.": "The longest transcript it may write, in tokens.",
};

export const plainText = (text: string): string => PLAIN[text] ?? text;

/**
 * A spec description as one readable line under a setting: command-line
 * references and technical sentences are left out; ``full`` keeps the original
 * for a tooltip when anything was left out.
 */
export function readableInfo(text: string | null | undefined): { short: string; full?: string } {
  const original = (text || "").trim();
  if (!original) return { short: "" };
  const cleaned = original.replace(/\s*\((?:[^()]*\bCLI\b[^()]*|[^()]*--[a-z][^()]*)\)/gi, "");
  // "...; structured voice input takes precedence" is about the runtime's own request.
  const plain = cleaned.replace(/;[^;.]*\btakes precedence\b/gi, "");
  // Not after "e.g." and the like, nor anywhere inside brackets.
  const sentences = plain.split(/(?<!\b(?:e\.g|i\.e|vs|etc|z\.B)\.)(?<=[.!?])\s+(?![^()]*\))/i);
  const kept = sentences.map((s) => s.trim()).filter((s) => s && !TECHNICAL.test(s));
  const short = kept.slice(0, 1).join(" ");
  return short === original ? { short } : { short, full: original };
}
