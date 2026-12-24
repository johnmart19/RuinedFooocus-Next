/** Chat's context: what the last turn used (from the backend), when to compact,
 * and which messages a compaction summarizes. */

export interface ContextUsage {
  /** The loaded model's context, in tokens (null when unknown). */
  context: number | null;
  /** The last prompt, as llama.cpp counted it. */
  prompt: number;
  cached: number;
  reply: number;
  free?: number;
  parts: Partial<Record<"system" | "memories" | "summary" | "tools" | "messages", number>>;
}

/** Characters per token, for text not counted yet (the message being sent). */
const CHARS_PER_TOKEN = 3.5;

export function estimateTokens(text: string): number {
  return Math.ceil(text.length / CHARS_PER_TOKEN);
}

/** Room a reply needs: the Max tokens asked for, within a quarter of the context. */
export function replyReserve(context: number, maxTokens: number): number {
  return Math.min(Math.max(256, maxTokens || 1024), Math.floor(context / 4));
}

/** The last turn's use, with these messages as the conversation instead of the counted ones. */
export function usageWith(
  usage: ContextUsage | null,
  messages: Array<{ content: string; compacted?: boolean }>,
): ContextUsage | null {
  if (!usage) return null;
  const size = messages.reduce(
    (sum, message) => sum + (message.compacted ? 0 : estimateTokens(message.content)),
    0,
  );
  const { messages: counted = 0, summary = 0 } = usage.parts;
  return {
    ...usage,
    prompt: Math.max(0, usage.prompt - counted - summary) + size,
    reply: 0,
    cached: 0,
    parts: { ...usage.parts, messages: size, summary: 0 },
  };
}

/** Whether the next turn would pass the compaction point (percent of the context). */
export function needsCompaction(
  usage: ContextUsage | null,
  thresholdPercent: number,
  nextText: string,
  maxTokens: number,
): boolean {
  if (!usage?.context || thresholdPercent <= 0) return false;
  // Only the conversation can be compacted: when it is small, the system prompt and
  // tools fill the context and summarizing would run after every reply (it did at
  // 4K, where Qwen4's tools took 1,583 tokens).
  const messages = (usage.parts.messages ?? 0) + usage.reply + estimateTokens(nextText);
  if (messages < Math.max(512, usage.context * 0.15)) return false;
  const next =
    usage.prompt + usage.reply + estimateTokens(nextText) + replyReserve(usage.context, maxTokens);
  return next > (usage.context * thresholdPercent) / 100;
}

/** The messages a compaction summarizes and the ones kept word for word: the
 * latest exchange stays, unless it is all there is. Messages already compacted
 * (still shown, no longer sent) are not counted. */
export function splitForCompaction<
  M extends { role: string; summary?: boolean; compacted?: boolean },
>(all: M[]): { older: M[]; kept: M[] } {
  const messages = all.filter((message) => !message.compacted);
  let start = messages.length;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i].role === "user" && !messages[i].summary) {
      start = i;
      break;
    }
  }
  const older = messages.slice(0, start);
  // Only a previous summary (or nothing) before the latest exchange: nothing to do.
  if (!older.some((message) => !message.summary)) return { older: [], kept: messages };
  return { older, kept: messages.slice(start) };
}

export function formatTokens(value: number): string {
  if (value >= 10000) return `${Math.round(value / 1000)}K`;
  if (value >= 1000) return `${(value / 1000).toFixed(1)}K`;
  return String(value);
}
