/** Sentences for the command line or the runtime's internals, and limits and
 * defaults the control already shows: kept in the tooltip, not shown inline. */
const TECHNICAL =
  /\bCLI\b|--[a-z]|\bprecedence:|^\s*default\b|\bdefaults? (?:to|is)\b|must be (?:finite|positive|non-?negative|in \()|\bstreaming mode\b|\bJSON\b/i;

/** Names and help that a workflow's or a voice package's author wrote for developers, in
 * plain words. The original help stays in the tooltip. */
const PLAIN: Record<string, string> = {
  "Create Video: codec": "Video codec",
  "VSR Decode: detail": "Added detail",
  "Noise schedule: shift": "Sampling shift",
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
  "Duration of each encoder window in seconds.": "How many seconds it listens to at once.",
  "Maximum network duration per offline chunk in seconds, rounded to the nearest 10 ms; each chunk resets network history, matching upstream.":
    "How many seconds it listens to at once.",
  "Positive duration rounding to at least one sample; sets fixed windows and the VAD maximum chunk length.":
    "How many seconds it listens to at once.",
  "Audio overlap between fixed continuation windows in seconds; in auto and auto_overlap it caps the margin left to the next window at the window edge, and auto_overlap starts each window this far before the previous one's last kept word ends.":
    "How much two parts share, so that no word is cut.",
  "Continuation window planning.": "How a long recording is split.",
  "Offline chunk mode: auto, fixed, vad, or none.": "How a long recording is split.",
  "Keep <|event|>/<|emotion|>/<|language|> tags inline in the output text.":
    "Keep notes such as laughter and emotion in the text.",
  "Audio language code.": "The language that is spoken.",
  "Recognition language, or auto to let the model infer it from the audio.":
    "Auto finds the spoken language.",
  "Predictor graph input token capacity; default min(512, model context length).":
    "The longest text it reads at once, in tokens.",
  "Maximum speech duration in seconds, rounded to the nearest 10 ms.":
    "Longer speech is split here.",
  "Maximum generated tokens per window.": "The longest text it may write, in tokens.",
  "Merge shorter internal silence gaps in offline VAD; milliseconds rounded to the nearest 10 ms.":
    "Shorter pauses do not split the speech.",
  "Silence confirmation duration in milliseconds, rounded to the nearest 10 ms.":
    "A pause this long ends the speech.",
  "No rules by default.": "Changes how words are pronounced.",
  "Optional prebuilt predictor tail token capacity; default 0.":
    "Extra room at the end of the text, in tokens.",
  "Return word-level timestamps.": "Also show when each word is spoken.",
  "Return word timestamps (single characters for Chinese, Japanese and Thai) derived from CTC token emission frames, 60 ms resolution.":
    "Also show when each word is spoken.",
  "Trailing probability smoothing window in milliseconds, rounded to the nearest 10 ms.":
    "Higher ignores short drops in the voice.",
  "Extend offline VAD segments on each side; milliseconds rounded to the nearest 10 ms.":
    "Room kept before and after the speech.",
  "0 is greedy decoding.": "0 always picks the most likely word; higher varies more.",
  "Flow denoising steps.": "More steps sound cleaner and take longer.",
  "Maximum codepoints per text chunk before synthesis.":
    "The longest piece of text it speaks at once, in letters.",
  "Framework text chunking mode.": "How a long text is split.",
  "Verbatim speech, intended clean text, or transcript-conditioned verbatimize.":
    "Every word as spoken, or cleaned up.",
  "Positive speech speed multiplier.": "1 is the normal speed; higher is faster.",
  "Positive speech speed multiplier": "1 is the normal speed; higher is faster.",
  "Built-in voice preset.": "Who speaks.",
  "Built-in voice preset": "Who speaks.",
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
