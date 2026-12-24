import { test } from "node:test";
import assert from "node:assert/strict";
import {
  needsCompaction,
  splitForCompaction,
  usageWith,
  type ContextUsage,
} from "../chatContext.ts";

const usage = (messages: number, tools: number, reply = 100): ContextUsage => ({
  context: 4096,
  prompt: messages + tools,
  cached: 0,
  reply,
  parts: { messages, tools },
});

test("a small conversation beside large tools is not compacted after every reply", () => {
  assert.equal(needsCompaction(usage(250, 1600), 75, "", 4096), false);
  assert.equal(needsCompaction(usage(1800, 600), 75, "", 4096), true);
  assert.equal(needsCompaction(usage(1800, 600), 0, "", 4096), false);
});

test("already compacted messages are not summarized again", () => {
  const messages = [
    { role: "user", content: "a", compacted: true },
    { role: "assistant", content: "b", compacted: true },
    { role: "assistant", content: "summary", summary: true },
    { role: "user", content: "c" },
    { role: "assistant", content: "d" },
    { role: "user", content: "e" },
    { role: "assistant", content: "f" },
  ];
  const { older, kept } = splitForCompaction(messages);
  assert.deepEqual(
    older.map((m) => m.content),
    ["summary", "c", "d"],
  );
  assert.deepEqual(
    kept.map((m) => m.content),
    ["e", "f"],
  );
  // Only a summary before the latest exchange: nothing to compact.
  assert.equal(splitForCompaction(messages.slice(0, 5)).older.length, 0);
});

test("the use of a shortened conversation counts its messages, not the dropped ones", () => {
  const before = usage(3000, 500);
  before.parts.summary = 200;
  before.prompt += 200;
  const after = usageWith(before, [
    { content: "x".repeat(350) },
    { content: "x".repeat(9999), compacted: true },
  ]);
  assert.equal(after?.prompt, 600);
  assert.equal(after?.parts.messages, 100);
  assert.equal(needsCompaction(before, 75, "", 4096), true);
  assert.equal(needsCompaction(after, 75, "", 4096), false);
  assert.equal(usageWith(null, []), null);
});
