import { test } from "node:test";
import assert from "node:assert/strict";

// The module keeps chats in localStorage: a small in-memory one, with a size limit.
const store = new Map<string, string>();
let limit = Infinity;
globalThis.localStorage = {
  getItem: (key: string) => store.get(key) ?? null,
  setItem: (key: string, value: string) => {
    if (value.length > limit) throw new Error("QuotaExceededError");
    store.set(key, value);
  },
  removeItem: (key: string) => void store.delete(key),
} as unknown as Storage;

const history = await import("../chatHistory.ts");
const message = (role: string, content: string) => ({ role, content });

test("a chat is saved, listed newest first, reopened and deleted", () => {
  store.clear();
  history.saveChat({ id: "a", title: "first", updated: 1, messages: [message("user", "hi")] });
  history.saveChat({ id: "b", title: "second", updated: 2, messages: [message("user", "yo")] });
  assert.deepEqual(
    history.loadChats().map((chat) => chat.id),
    ["b", "a"],
  );
  assert.equal(history.currentChatId(), "b");
  history.deleteChat("b");
  assert.equal(history.currentChatId(), null);
  assert.deepEqual(
    history.loadChats().map((chat) => chat.id),
    ["a"],
  );
});

test("an empty chat is not listed", () => {
  store.clear();
  history.saveChat({ id: "a", title: "", updated: 1, messages: [] });
  assert.deepEqual(history.loadChats(), []);
});

test("when storage is full the oldest chats go first", () => {
  store.clear();
  limit = Infinity;
  for (let i = 0; i < 5; i += 1) {
    history.saveChat({
      id: `c${i}`,
      title: "",
      updated: i,
      messages: [message("user", "x".repeat(50))],
    });
  }
  limit = 250;
  history.saveChat({ id: "new", title: "", updated: 9, messages: [message("user", "y")] });
  const ids = history.loadChats().map((chat) => chat.id);
  assert.equal(ids[0], "new");
  assert.ok(ids.length < 6);
  limit = Infinity;
});

test("jobs of an earlier backend run are no longer shown, and are known for review", () => {
  const saved = [message("assistant", "Here: [[rf-job:12]] and [[rf-job:3]]")];
  assert.deepEqual(history.chatJobIds(saved), [12, 3]);
  assert.equal(
    history.forgetEarlierJobs(saved)[0].content,
    "Here: [[rf-job:-1]] and [[rf-job:-1]]",
  );
});

test("the title is the first request, shortened", () => {
  assert.equal(
    history.chatTitle([message("assistant", "x"), message("user", "  draw\n a fox ")]),
    "draw a fox",
  );
  assert.equal(history.chatTitle([message("user", "z".repeat(80))]).length, 60);
});

test("a check that found a mistake but made nothing new asks for the repair", () => {
  assert.equal(history.needsRepair("FIX: one paper boat, no people"), true);
  assert.equal(history.needsRepair("**FIX:** a red boat"), true);
  assert.equal(history.needsRepair("FIX: a red boat\n\n[[rf-job:7]]"), false);
  assert.equal(history.needsRepair("MATCH\nThe boat floats."), false);
  assert.equal(history.needsRepair("Fixing nothing"), false);
});

test("turns the page sent itself are known, also in chats saved before", () => {
  assert.equal(history.sentByPage({ images: ["D:\\uploads\\chat-reviews\\a-review.png"] }), true);
  assert.equal(history.sentByPage({ auto: true }), true);
  assert.equal(history.sentByPage({ images: ["/uploads/cat.png"] }), false);
  assert.equal(history.sentByPage({}), false);
});

test("the verdict of a check is shown in words", () => {
  const words = (reply: string) => history.verdictWords(reply, "Fits.", "Not yet:");
  assert.equal(words("MATCH\nThe boat floats."), "**Fits.** The boat floats.");
  assert.equal(words("**FIX:** a red boat"), "**Not yet:** a red boat");
  assert.equal(words("MATCH"), "**Fits.**");
  assert.equal(words("The boat floats."), "The boat floats.");
});

test("a thought that was only closed is shown as a thought", () => {
  const { withThoughtOpened } = history;
  assert.equal(withThoughtOpened("9 or 10?</think>9 boats."), "<think>9 or 10?</think>9 boats.");
  assert.equal(withThoughtOpened("<think>Hm</think>9 boats."), "<think>Hm</think>9 boats.");
  assert.equal(withThoughtOpened("9 boats."), "9 boats.");
});

test("a verdict after a thought still counts", () => {
  assert.equal(history.needsRepair("<think>Two people?</think>\n\nFIX: one boat"), true);
  assert.equal(history.needsRepair("<think>FIX it?</think>MATCH"), false);
  assert.equal(
    history.verdictWords("<think>Hm</think>\n\nMATCH\nA dragon.", "Fits.", "Not yet:"),
    "<think>Hm</think>**Fits.** A dragon.",
  );
});

test("a job started right after a restart is not called gone", () => {
  const chat = [message("assistant", "old [[rf-job:3]]"), message("assistant", "new [[rf-job:1]]")];
  const shown = history.forgetEarlierJobs(chat, 1).map((item) => item.content);
  assert.deepEqual(shown, ["old [[rf-job:-1]]", "new [[rf-job:1]]"]);
});

test("an edited message replaces the old one and everything after it", () => {
  const chat = [
    message("user", "a cat"),
    message("assistant", "here"),
    { ...message("user", "make it red"), images: ["cat.png"] },
    message("assistant", "done"),
    message("user", "thanks"),
  ];
  const edited = history.withMessageEdited(chat, 2, "make it blue");
  assert.deepEqual(edited.slice(0, 2), chat.slice(0, 2));
  assert.deepEqual(edited.slice(2), [{ ...message("user", "make it blue"), images: ["cat.png"] }]);
  assert.equal(chat[2].content, "make it red");
});

test("messages are sent again when the summary that stood in for them is dropped", () => {
  const old = (role: string, content: string) => ({ ...message(role, content), compacted: true });
  const summary = { ...message("assistant", "so far"), summary: true };
  const sent = (messages: Array<{ content: string; compacted?: boolean }>) =>
    messages.filter((row) => !row.compacted).map((row) => row.content);
  const once = [
    old("user", "a"),
    old("assistant", "b"),
    old("user", "c"),
    summary,
    message("user", "d"),
  ];
  assert.deepEqual(sent(history.withMessageEdited(once, 2, "C")), ["a", "b", "C"]);
  assert.deepEqual(sent(history.withMessageEdited(once, 4, "D")), ["so far", "D"]);
  // Compacted twice: the first summary covers what stands before it again.
  const twice = [old("user", "a"), { ...summary, compacted: true }, old("user", "b"), summary];
  assert.deepEqual(sent(history.withMessageEdited(twice, 2, "B")), ["so far", "B"]);
});

test("a chat too long for the browser's storage does not take the others with it", () => {
  store.clear();
  history.saveChat({ id: "a", title: "first", updated: 1, messages: [message("user", "hi")] });
  limit = 400;
  history.saveChat({
    id: "b",
    title: "long",
    updated: 2,
    messages: [message("user", "x".repeat(500))],
  });
  limit = Infinity;
  assert.deepEqual(
    history.loadChats().map((chat) => chat.id),
    ["a"],
  );
});
