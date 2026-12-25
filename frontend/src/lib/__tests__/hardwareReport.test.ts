import { test } from "node:test";
import assert from "node:assert/strict";
import { chatFacts } from "../chatDiagnostics.ts";
import { reportRows, reportText, type HardwareReport } from "../hardwareReport.ts";

const report: HardwareReport = {
  app: "2.2.3",
  system: "Windows 11 (26300)",
  processor: "AMD Ryzen 7",
  cores: 8,
  memory_total: 64 * 1024 ** 3,
  memory_free: 40 * 1024 ** 3,
  disk_free: 512 * 1024 ** 3,
  gpus: [{ name: "Radeon RX", memory: 24 * 1024 ** 3, driver: "26.12.1" }],
  torch: { version: "2.15.0", kind: "rocm" },
  running: "rocm",
  comfyui: "0.50.0",
  llama: ["b13712 (Vulkan)"],
  audio_cpp: null,
  update: { checked_at: 1798168770, ok: true },
  problems: [],
};
const same = (text: string, vars?: Record<string, string | number>) =>
  Object.entries(vars ?? {}).reduce((out, [k, v]) => out.replaceAll(`{${k}}`, String(v)), text);

test("the report reads as sentences, with a real date", () => {
  const rows = new Map(reportRows(report, same, "en-GB"));
  assert.equal(rows.get("Graphics card"), "Radeon RX · 24.0 GB · driver 26.12.1");
  assert.equal(rows.get("Processor"), "AMD Ryzen 7 · 8 cores");
  assert.match(rows.get("Last update check") ?? "", /2026.*no problems/);
  assert.equal(rows.get("audio.cpp"), "Not installed yet: RF downloads it when it is needed");
});

test("the copy for support is plain text with the problems and what to do", () => {
  const text = reportText({ ...report, problems: [{ text: "Disk full.", action: "Free space." }] });
  assert.match(text, /- Disk full\. Free space\./);
  assert.doesNotMatch(text, /[{}"]|undefined|null/);
  assert.match(reportText({ ...report, gpus: [], cores: null }), /Graphics card: None found/);
});

test("the chat runtime is told in words, without folders", () => {
  const facts = chatFacts(
    {
      models: [1, 2],
      active_model: "C:\\Users\\me\\models\\Qwen.gguf",
      load_state: { phase: "ready" },
      runtime_snapshot: {
        effective: { context: 8192, backend: "Vulkan" },
        placement: { layers: { offloaded: 33, total: 33 } },
      },
      runtime_info: "**llama.cpp:** b13712 / win-vulkan",
    },
    same,
  );
  const rows = new Map(facts);
  assert.equal(rows.get("Active model"), "Qwen.gguf");
  assert.equal(rows.get("Load state"), "Ready");
  assert.equal(rows.get("Layers on the graphics card"), "33 of 33");
  assert.equal(rows.get("Installed llama.cpp"), "b13712 / win-vulkan");
  assert.equal(rows.has("Fell back because"), false);
  assert.ok(chatFacts({ models: [] }, same).every(([, value]) => value));
});
