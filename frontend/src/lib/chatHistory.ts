/** Chat conversations kept in the browser (the desktop app's webview keeps them too),
 * so a reload, a tab switch or "New chat" no longer loses them. */

const KEY = "rf.chat.history";
const CURRENT = "rf.chat.current";
const MAX_CHATS = 30;

export interface SavedChat<M> {
  id: string;
  title: string;
  updated: number;
  /** The backend run the chat was last saved in: job numbers restart with each run. */
  run?: string;
  messages: M[];
}

export function loadChats<M>(): SavedChat<M>[] {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || "[]");
    return Array.isArray(saved) ? saved.filter((chat) => chat && Array.isArray(chat.messages)) : [];
  } catch {
    return [];
  }
}

function write<M>(chats: SavedChat<M>[]) {
  // Newest first; when the browser's storage is full the oldest chats go first. One chat
  // too long to be kept at all must not take the others with it: then nothing changes.
  let kept = chats.slice(0, MAX_CHATS);
  if (!kept.length) {
    localStorage.removeItem(KEY);
    return;
  }
  while (kept.length) {
    try {
      localStorage.setItem(KEY, JSON.stringify(kept));
      return;
    } catch {
      kept = kept.slice(0, -1);
    }
  }
}

export function saveChat<M>(chat: SavedChat<M>) {
  const others = loadChats<M>().filter((item) => item.id !== chat.id);
  write(chat.messages.length ? [chat, ...others] : others);
  try {
    localStorage.setItem(CURRENT, chat.id);
  } catch {
    // The storage is full to the last byte: a reload opens an earlier chat.
  }
}

export function deleteChat(id: string) {
  write(loadChats().filter((item) => item.id !== id));
  if (localStorage.getItem(CURRENT) === id) localStorage.removeItem(CURRENT);
}

export function currentChatId(): string | null {
  return localStorage.getItem(CURRENT);
}

export function newChatId(): string {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

/** The first thing the user asked, as the chat's name in Recent chats. */
export function chatTitle(messages: Array<{ role: string; content: string }>): string {
  const first = messages.find((message) => message.role === "user")?.content || "";
  const line = first.replace(/\s+/g, " ").trim();
  return line.length > 60 ? `${line.slice(0, 57)}...` : line;
}

/** The conversation with one of the user's messages rewritten: what followed is gone, its
 * attachments stay. A summary that covered it is gone too, so the messages that summary
 * stood in for are sent to the model again. */
export function withMessageEdited<
  M extends { role: string; content: string; summary?: boolean; compacted?: boolean },
>(messages: M[], index: number, text: string): M[] {
  const kept = [...messages.slice(0, index), { ...messages[index], content: text }];
  // An earlier summary still covers what stands before it.
  const summary = kept.findLastIndex((message) => message.summary);
  return kept.map((message, at) =>
    at >= summary && message.compacted ? { ...message, compacted: undefined } : message,
  );
}

const JOB = /\[\[rf-job:(-?\d+)\]\]/g;

/** Job numbers in a chat's replies. */
export function chatJobIds(messages: Array<{ content: string }>): number[] {
  return messages.flatMap((message) =>
    [...message.content.matchAll(JOB)].map((match) => Number(match[1])),
  );
}

/** A turn the page sent itself (the check of a finished video or 3D model, or asking
 * for the repair), not something the user wrote. */
export function sentByPage(message: { auto?: boolean; images?: string[] }): boolean {
  return !!message.auto || /[\\/]chat-reviews[\\/]/.test(message.images?.[0] ?? "");
}

/** A reply that closes a thought it never opened (small models think aloud although
 * thinking is off, and then write "</think>"): what comes before it was the thought. */
export function withThoughtOpened(reply: string): string {
  const end = reply.indexOf("</think>");
  const start = reply.indexOf("<think>");
  return end >= 0 && (start < 0 || start > end) ? `<think>${reply}` : reply;
}

/** The verdict of a check in words: the model answers MATCH or FIX: and what to change. */
export function verdictWords(reply: string, fits: string, wrong: string): string {
  const [thought, answer] = splitThought(reply);
  const said = /^[\s*_#`]*(MATCH|FIX)\b[\s*_`:.]*/i.exec(answer);
  if (!said) return reply;
  const rest = answer.slice(said[0].length);
  const verdict = `**${said[1].toUpperCase() === "MATCH" ? fits : wrong}**`;
  return thought + (rest ? `${verdict} ${rest}` : verdict);
}

/** A reply's thoughts (with their tags) and what it says after them. */
function splitThought(reply: string): [string, string] {
  const end = reply.lastIndexOf("</think>");
  const at = end < 0 ? 0 : end + "</think>".length;
  return [reply.slice(0, at), reply.slice(at)];
}

/** The check found a mistake, yet the model only described it: no new job started. */
export function needsRepair(reply: string): boolean {
  const [, said] = splitThought(reply);
  return /^[\s*_#`]*FIX\b/i.test(said) && !chatJobIds([{ content: reply }]).length;
}

/** A chat saved in an earlier backend run: its job cards would show whatever job
 * now has that number, so they say the job is no longer available instead. */
export function forgetEarlierJobs<M extends { content: string }>(
  messages: M[],
  /** Only the first ones, which were saved then; what came after is of this run. */
  saved = messages.length,
): M[] {
  return messages.map((message, index) =>
    index < saved
      ? { ...message, content: message.content.replace(JOB, "[[rf-job:-1]]") }
      : message,
  );
}
