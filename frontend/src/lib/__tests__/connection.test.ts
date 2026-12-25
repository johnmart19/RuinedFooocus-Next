import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { checkBackend, errorText } from "../../api/client.ts";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});
const answers = (body: unknown, status = 200) => {
  const asked: Array<{ url: string; headers: unknown }> = [];
  globalThis.fetch = (async (url: string, init: RequestInit) => {
    asked.push({ url, headers: init.headers });
    return new Response(typeof body === "string" ? body : JSON.stringify(body), { status });
  }) as typeof fetch;
  return asked;
};

describe("connecting to a backend", () => {
  it("asks the address with its key before it is used", async () => {
    const asked = answers({ authenticated: true, login_required: false });
    await checkBackend(" http://pc:7860// ", " key ");
    assert.equal(asked[0].url, "http://pc:7860/api/v1/auth/me");
    assert.deepEqual(asked[0].headers, { "X-RF-Token": "key" });
  });

  it("refuses another server, an error and silence", async () => {
    for (const make of [
      () => answers("<html>router</html>"),
      () => answers({ hello: 1 }),
      () => answers({ authenticated: false }, 500),
      () => {
        globalThis.fetch = (async () => {
          throw new TypeError("Failed to fetch");
        }) as typeof fetch;
      },
    ]) {
      make();
      await assert.rejects(checkBackend("http://pc:1", ""), /No RuinedFooocus answers/);
    }
  });

  it("takes one that asks to sign in, and says when only a token opens it", async () => {
    answers({ authenticated: false, login_required: true });
    await checkBackend("http://pc:1", "");
    answers({ authenticated: false, login_required: false });
    await assert.rejects(checkBackend("http://pc:1", "wrong"), /needs its token/);
  });

  it("reads FastAPI's list of problems", () => {
    assert.equal(errorText("plain"), "plain");
    assert.equal(
      errorText([{ loc: ["body", "width"], msg: "Input should be a number" }, { msg: "Bad" }]),
      "width: Input should be a number; Bad",
    );
    assert.equal(errorText({ a: 1 }), null);
  });
});
