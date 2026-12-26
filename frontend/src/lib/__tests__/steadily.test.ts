import assert from "node:assert/strict";
import { it, mock } from "node:test";
import { steadily } from "../steadily.ts";

it("shows many changes a few times, and never loses the last", () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    let text = "";
    const shown: string[] = [];
    const reply = steadily(() => shown.push(text), 50);
    for (const word of ["a", "b", "c"]) {
      text += word;
      reply.soon();
    }
    assert.deepEqual(shown, []);
    mock.timers.tick(50);
    assert.deepEqual(shown, ["abc"]);
    text += "d";
    reply.soon();
    reply.now(); // The reply ended before the next turn.
    assert.deepEqual(shown, ["abc", "abcd"]);
    reply.now();
    mock.timers.tick(100);
    assert.equal(shown.length, 2);
  } finally {
    mock.timers.reset();
  }
});
