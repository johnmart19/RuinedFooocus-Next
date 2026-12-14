import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  canReveal,
  copyText,
  revealResult,
  saveResult,
  type ActionBridge,
} from "../resultActions.ts";

function bridge(overrides: Partial<ActionBridge> = {}) {
  const calls: unknown[][] = [];
  const b: ActionBridge = {
    tauri: true,
    remoteBackend: false,
    invoke: async (...args) => void calls.push(["invoke", ...args]),
    saveDialog: async (name) => (calls.push(["dialog", name]), `D:\\Saved\\${name}`),
    fetchBytes: async (url) => (calls.push(["fetch", url]), new Uint8Array([1, 2])),
    browserDownload: (url, name) => void calls.push(["download", url, name]),
    writeClipboard: async (text) => void calls.push(["clip", text]),
    ...overrides,
  };
  return { b, calls };
}

const file = {
  path: "D:\\RuinedFooocus\\outputs\\2026-12-15\\Ünï name.png",
  url: "/api/v1/media/file?path=x",
};

describe("result actions", () => {
  it("desktop with its own backend copies the file to the chosen place", async () => {
    const { b, calls } = bridge();
    assert.equal(await saveResult(file, b), "saved");
    assert.deepEqual(calls, [
      ["dialog", "Ünï name.png"],
      ["invoke", "save_result_copy", { from: file.path, to: "D:\\Saved\\Ünï name.png" }],
    ]);
  });

  it("desktop with a remote backend downloads the bytes and writes them", async () => {
    const { b, calls } = bridge({ remoteBackend: true });
    assert.equal(await saveResult(file, b), "saved");
    assert.deepEqual(calls[1], ["fetch", file.url]);
    assert.equal(calls[2][1], "save_result_bytes");
    assert.deepEqual(calls[2][3], {
      headers: { "x-rf-path": encodeURIComponent("D:\\Saved\\Ünï name.png") },
    });
  });

  it("a cancelled dialog saves nothing and is not reported as saved", async () => {
    const { b, calls } = bridge({ saveDialog: async () => null });
    assert.equal(await saveResult(file, b), "cancelled");
    assert.equal(calls.length, 0);
  });

  it("a failed write is an error, not a success", async () => {
    const { b } = bridge({
      invoke: async () => {
        throw new Error("The chosen folder does not exist.");
      },
    });
    await assert.rejects(saveResult(file, b), /folder does not exist/);
  });

  it("the browser downloads with the file's name", async () => {
    const { b, calls } = bridge({ tauri: false });
    assert.equal(await saveResult(file, b), "downloaded");
    assert.deepEqual(calls, [["download", file.url, "Ünï name.png"]]);
  });

  it("reveal runs the native command only when the file is on this machine", async () => {
    const { b, calls } = bridge();
    await revealResult(file, b);
    assert.deepEqual(calls, [["invoke", "reveal_in_folder", { path: file.path }]]);
    assert.equal(canReveal({ tauri: true, remoteBackend: true }), false);
    assert.equal(canReveal({ tauri: false, remoteBackend: false }), false);
    await assert.rejects(revealResult(file, bridge({ remoteBackend: true }).b));
  });

  it("copy reports success only once the clipboard took the text", async () => {
    assert.equal(await copyText("hi", bridge().b), true);
    const denied = bridge({
      writeClipboard: async () => {
        throw new Error("denied");
      },
    });
    assert.equal(await copyText("hi", denied.b), false);
  });
});
