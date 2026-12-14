import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { latestOnly } from "../latest.ts";

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

describe("only the newest request is applied", () => {
  it("ignores a slow answer for an earlier selection", async () => {
    const latest = latestOnly();
    let shown = "";
    const select = async (path: string, delay: number) => {
      const token = latest.start();
      await wait(delay);
      if (latest.isCurrent(token)) shown = path;
    };
    const a = select("a.png", 440);
    await wait(70);
    const b = select("b.png", 20);
    await Promise.all([a, b]);
    assert.equal(shown, "b.png");
  });

  it("ignores a late error too", async () => {
    const latest = latestOnly();
    let error = false;
    const first = latest.start();
    latest.start();
    if (latest.isCurrent(first)) error = true;
    assert.equal(error, false);
  });
});
