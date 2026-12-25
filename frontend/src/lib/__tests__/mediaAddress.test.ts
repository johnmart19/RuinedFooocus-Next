import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { adoptAppToken, mediaUrl, setApiConnection } from "../../api/client.ts";

const page = globalThis as unknown as Record<string, unknown>;

/** The desktop app's window, with the storage that lasts while it is open. */
function openWindow() {
  const kept = new Map<string, string>();
  page.window = { __TAURI_INTERNALS__: {}, location: { origin: "http://tauri.localhost" } };
  page.sessionStorage = {
    getItem: (key: string) => kept.get(key) ?? null,
    setItem: (key: string, value: string) => void kept.set(key, value),
    removeItem: (key: string) => void kept.delete(key),
  };
}
afterEach(() => {
  setApiConnection("", "");
  delete page.window;
  delete page.sessionStorage;
});

describe("addresses of pictures and files", () => {
  it("carry the token of the backend that runs now", () => {
    setApiConnection("http://127.0.0.1:5001", "one");
    const before = mediaUrl("/api/v1/media/file?path=C%3A%5Ca%20b.png");
    assert.equal(new URL(before).searchParams.get("token"), "one");
    // Restarted: another port, another token. A draft still holds the full address.
    setApiConnection("http://127.0.0.1:5002", "two");
    const after = new URL(mediaUrl(before));
    assert.equal(after.origin, "http://127.0.0.1:5002");
    assert.equal(after.searchParams.get("path"), "C:\\a b.png");
    assert.deepEqual(after.searchParams.getAll("token"), ["two"]);
    assert.equal(mediaUrl(after.href), after.href);
  });

  it("give the token to no other server", () => {
    setApiConnection("http://127.0.0.1:5001", "secret");
    for (const other of [
      "http://127.0.0.1:5001@evil.example/api/v1/a.png",
      "http://127.0.0.1:50011/a.png",
      "http://127.0.0.1:8188/view?filename=a.png",
      "https://site.example/api/v1/images/a.jpg",
      "data:image/png;base64,AA",
      "blob:http://tauri.localhost/1",
    ])
      assert.equal(mediaUrl(other), other);
  });

  it("keep the folder of a site that RF is served from", () => {
    setApiConnection("https://home.example/rf/", "t");
    const address = "https://home.example/rf/api/v1/media/file?path=a.png&token=t";
    assert.equal(mediaUrl("/api/v1/media/file?path=a.png"), address);
    assert.equal(mediaUrl(address), address);
  });
});

describe("the desktop app at an RF it did not start", () => {
  it("keeps its sign-in for that address only", () => {
    openWindow();
    setApiConnection("http://pc:7860", "");
    adoptAppToken("signed-in", true);
    setApiConnection("http://pc:7860/", ""); // The window was reloaded.
    assert.match(mediaUrl("/api/v1/x"), /token=signed-in$/);
    setApiConnection("http://other:7860", "");
    assert.equal(mediaUrl("/api/v1/x"), "http://other:7860/api/v1/x");
    setApiConnection("http://pc:7860", "");
    adoptAppToken(""); // Signed out.
    setApiConnection("http://pc:7860", "");
    assert.equal(mediaUrl("/api/v1/x"), "http://pc:7860/api/v1/x");
  });
});
