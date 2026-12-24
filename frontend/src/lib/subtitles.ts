/** Subtitles (SRT, WebVTT) from a transcript's timings: its words when there are any,
 * else its segments or speaker turns, cut into pieces that can be read on a video. */

export interface TimedText {
  start?: number;
  end?: number;
  text?: string;
  word?: string;
  speaker_id?: string | number;
  speaker?: string | number;
}

export interface Cue {
  start: number;
  end: number;
  text: string;
}

/** Two lines of about 42 characters, and no longer on screen than 6 seconds. */
const LINE = 42;
const MOST = LINE * 2;
const LONGEST = 6;
/** A pause this long starts a new subtitle. */
const PAUSE = 0.7;
/** Languages written without spaces: a character is about two Latin ones wide. */
const WIDE = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef]/;
const UNSPACED = /[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f]/;

const width = (text: string) =>
  [...text].reduce((sum, letter) => sum + (WIDE.test(letter) ? 2 : 1), 0);

/** The words as text: no space in Chinese, Japanese or Thai, nor before punctuation. */
function join(left: string, right: string): string {
  if (!left) return right.trimStart();
  if (/^\s/.test(right) || /^[,.!?;:%)\]}»”…、。！？，]/.test(right)) return left + right;
  if (UNSPACED.test(left.slice(-1)) && UNSPACED.test(right[0] ?? "")) return left + right;
  return `${left} ${right}`;
}

function timed(items: TimedText[] | undefined): Cue[] {
  return (items ?? [])
    .map((item) => ({
      start: Number(item.start),
      end: Number(item.end),
      text: (item.text ?? item.word ?? "").trim(),
    }))
    .filter((cue) => cue.text && Number.isFinite(cue.start) && Number.isFinite(cue.end));
}

function fromWords(words: Cue[]): Cue[] {
  const cues: Cue[] = [];
  let open: Cue | null = null;
  for (const word of words) {
    const longer: string = open ? join(open.text, word.text) : "";
    if (
      open &&
      word.start - open.end < PAUSE &&
      width(longer) <= MOST &&
      word.end - open.start <= LONGEST &&
      !(/[.!?。！？…]["”»)]?$/.test(open.text) && width(open.text) > LINE / 2)
    ) {
      open.text = longer;
      open.end = Math.max(open.end, word.end);
    } else {
      open = { ...word };
      cues.push(open);
    }
  }
  return cues;
}

/** A long passage as several subtitles, its time shared out by length. */
function fromPassage(cue: Cue): Cue[] {
  if (width(cue.text) <= MOST && cue.end - cue.start <= LONGEST) return [cue];
  const parts = UNSPACED.test(cue.text) ? [...cue.text] : cue.text.split(/\s+/);
  const total = parts.reduce((sum, part) => sum + width(part) + 1, 0);
  let at = cue.start;
  const words = parts.map((text) => {
    const start = at;
    at += ((cue.end - cue.start) * (width(text) + 1)) / total;
    return { start, end: at, text };
  });
  return fromWords(words);
}

/** At most two lines, the break nearest the middle. */
function lines(text: string): string {
  if (width(text) <= LINE || !text.includes(" ")) return text;
  let best = -1;
  for (let at = text.indexOf(" "); at >= 0; at = text.indexOf(" ", at + 1)) {
    if (best < 0 || Math.abs(at - text.length / 2) < Math.abs(best - text.length / 2)) best = at;
  }
  return `${text.slice(0, best)}\n${text.slice(best + 1)}`;
}

/** The subtitles of a result, or none when it has no timed text. */
export function subtitleCues(
  details:
    { words?: TimedText[]; segments?: TimedText[]; speaker_turns?: TimedText[] } | null | undefined,
): Cue[] {
  const words = timed(details?.words);
  const passages = timed(details?.segments).length ? details?.segments : details?.speaker_turns;
  const cues = words.length ? fromWords(words) : timed(passages).flatMap(fromPassage);
  cues.sort((a, b) => a.start - b.start);
  return cues.map((cue, index) => {
    // Readable for a second where the next one leaves room, and never over the next.
    const next = cues[index + 1]?.start ?? Infinity;
    const end = Math.min(Math.max(cue.end, cue.start + 1), Math.max(next, cue.start + 0.1));
    return { start: Math.max(0, cue.start), end, text: lines(cue.text) };
  });
}

function clock(seconds: number, mark: "," | "."): string {
  const total = Math.round(seconds * 1000);
  const part = (value: number, size = 2) => String(Math.floor(value)).padStart(size, "0");
  return `${part(total / 3600000)}:${part((total / 60000) % 60)}:${part((total / 1000) % 60)}${mark}${part(total % 1000, 3)}`;
}

export function subtitleFile(cues: Cue[], format: "srt" | "vtt"): string {
  const mark = format === "srt" ? "," : ".";
  const text = (cue: Cue) =>
    // "&" and "<" start codes in WebVTT.
    format === "srt" ? cue.text : cue.text.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  const blocks = cues.map(
    (cue, index) =>
      `${format === "srt" ? `${index + 1}\n` : ""}${clock(cue.start, mark)} --> ${clock(cue.end, mark)}\n${text(cue)}\n`,
  );
  return (format === "srt" ? "" : "WEBVTT\n\n") + blocks.join("\n");
}

/** "talk.mp4" → "talk.srt": players find subtitles by the video's name. */
export const subtitleName = (source: string | undefined, format: "srt" | "vtt"): string =>
  `${(source?.split(/[\\/]/).pop() || "subtitles").replace(/\.[^.]+$/, "")}.${format}`;
