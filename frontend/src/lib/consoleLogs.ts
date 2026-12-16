export type ConsoleLevel = "error" | "warn" | "success" | "progress" | "info";

export interface ConsoleEntry {
  id: string;
  text: string;
  stream: "stdout" | "stderr";
  level: ConsoleLevel;
  progressKey: string | null;
}

const ANSI_SEQUENCE_RE =
  // eslint-disable-next-line no-control-regex
  /\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-_]|.)/g;
// CSI sequences that move the cursor or clear the current line act as frame breaks.
// eslint-disable-next-line no-control-regex
const FRAME_BREAK_RE = /\x1b\[[0-9;?]*[ABEFGHJKf]|\r/g;
// eslint-disable-next-line no-control-regex
const CONTROL_CHAR_RE = /[\x00-\x08\x0b-\x1f\x7f]/g;

/** Removes ANSI escapes and stray control chars (preserving spaces and tabs). */
export function stripAnsiAndControl(raw: string): string {
  return raw.replace(ANSI_SEQUENCE_RE, "").replace(CONTROL_CHAR_RE, "");
}

/** Splits raw terminal output (with `\r` or cursor-up escapes) into clean single frames. */
export function splitTerminalChunks(raw: string): string[] {
  if (!raw) return [];
  const parts = raw.split(FRAME_BREAK_RE);
  const frames: string[] = [];
  for (const part of parts) {
    const cleaned = stripAnsiAndControl(part).trim();
    if (cleaned) frames.push(cleaned);
  }
  return frames;
}

/** Extracts a shared progress-bar track key so repeated ticks update in place. */
export function extractProgressKey(text: string): string | null {
  const body = text.replace(/^\[stderr\]\s*/, "").trim();
  for (const marker of [": downloading bytes:", ": reconstructing file:", ": hashing"]) {
    const pos = body.indexOf(marker);
    if (pos >= 0) {
      return `xet:${body.slice(0, pos)}${marker}`;
    }
  }
  const pctMatch = body.match(/^(.*?)\b\d{1,3}%[|[[]/);
  if (pctMatch) {
    const prefix = pctMatch[1].trim().replace(/:$/, "").trim();
    return `tqdm:${prefix || "default"}`;
  }
  return null;
}

/** Replaces jagged Unicode block progress bars with fixed-width ASCII bars for aligned rendering. */
export function normalizeProgressText(text: string): string {
  // Turn `<pct>%|████▍    |` or `downloading bytes: ██▎ | 1.2GB` into crisp ASCII spacing.
  const pctMatch = text.match(/\b(\d{1,3})%/);
  const pct = pctMatch ? Math.min(100, Math.max(0, Number(pctMatch[1]))) : null;
  let normalized = text.replace(/\|\s*[\u2580-\u259f ]+\s*\|/g, () => {
    if (pct === null) return "·";
    const filled = Math.round((pct / 100) * 10);
    return `[${"#".repeat(filled)}${"-".repeat(10 - filled)}]`;
  });
  normalized = normalized.replace(/:\s*[\u2580-\u259f ]+\s*\|\s*/g, ": ");
  return normalized.replace(/\s{2,}\|/g, " |").trim();
}

export function hasExplicitErrorPrefix(text: string): boolean {
  return /^(?:err(?:or)?|critical|fatal)\b[:\s-]/i.test(text.trimStart());
}

export function hasExplicitWarnPrefix(text: string): boolean {
  return /^(?:warn(?:ing)?)\b[:\s-]/i.test(text.trimStart());
}

export function classifyConsoleLine(text: string, stream: "stdout" | "stderr"): ConsoleLevel {
  const progress = extractProgressKey(text);
  if (progress) {
    if (/\b100%/.test(text)) return "success";
    return "progress";
  }
  if (/^RF_SERVER_READY\b/.test(text) || /Uvicorn running on/i.test(text)) {
    return "success";
  }
  if (
    /^(?:Traceback \(most recent call last\)|FATAL\b|CRITICAL\b|[A-Za-z_]*Error:|Exception:|Failed to spawn|Backend process exited)/i.test(
      text,
    ) ||
    /\b(?:ERROR|CRITICAL|FATAL)\b[:\s]/.test(text)
  ) {
    return "error";
  }
  if (/\b(?:WARNING|WARN|UserWarning|DeprecationWarning|FutureWarning)\b[:\s]?/i.test(text)) {
    return "warn";
  }
  if (stream === "stderr" && /^File\s+".+",\s+line\s+\d+/.test(text)) {
    return "error";
  }
  return "info";
}

function unwrapStream(raw: string): { stream: "stdout" | "stderr"; body: string } {
  if (raw.startsWith("[stderr] ")) {
    return { stream: "stderr", body: raw.slice("[stderr] ".length) };
  }
  return { stream: "stdout", body: raw };
}

/** Appends one incoming raw log chunk while updating matching recent progress bars in place. */
export function appendRawConsoleLog(
  prev: readonly string[],
  incoming: string,
  maxLines = 500,
): string[] {
  const { stream, body } = unwrapStream(incoming);
  const frames = splitTerminalChunks(body);
  if (frames.length === 0) return prev as string[];

  let next = [...prev];
  for (const frame of frames) {
    const cleanLine = stream === "stderr" ? `[stderr] ${frame}` : frame;
    const key = extractProgressKey(cleanLine);
    if (key) {
      const searchStart = Math.max(0, next.length - 8);
      let replaced = false;
      for (let i = next.length - 1; i >= searchStart; i -= 1) {
        if (extractProgressKey(next[i]) === key) {
          next[i] = cleanLine;
          replaced = true;
          break;
        }
      }
      if (replaced) continue;
    }
    if (next.length >= maxLines) {
      next = next.slice(next.length - maxLines + 1);
    }
    next.push(cleanLine);
  }
  return next;
}

/** Parses stored raw backend logs into normalized, deduplicated console rows for display. */
export function parseConsoleLogs(rawLines: readonly string[]): ConsoleEntry[] {
  const normalizedRaw: string[] = [];
  for (const line of rawLines) {
    const updated = appendRawConsoleLog(normalizedRaw, line, Number.MAX_SAFE_INTEGER);
    normalizedRaw.length = 0;
    normalizedRaw.push(...updated);
  }
  return normalizedRaw.map((line, index) => {
    const { stream, body } = unwrapStream(line);
    const progressKey = extractProgressKey(body);
    const level = classifyConsoleLine(body, stream);
    const cleaned = normalizeProgressText(body);
    return {
      id: `${index}:${progressKey || level}`,
      text: cleaned,
      stream,
      level,
      progressKey,
    };
  });
}
