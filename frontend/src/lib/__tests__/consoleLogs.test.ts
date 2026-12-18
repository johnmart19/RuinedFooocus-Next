import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  appendRawConsoleLog,
  classifyConsoleLine,
  consoleSource,
  extractProgressKey,
  hasExplicitErrorPrefix,
  hasExplicitWarnPrefix,
  normalizeProgressText,
  parseConsoleLogs,
  splitTerminalChunks,
} from "../consoleLogs.ts";

describe("consoleLogs", () => {
  it("splits concatenated ANSI cursor-up and CR progress frames cleanly", () => {
    const dirty =
      "[stderr] split_files/text_encoders/mistral_3_smal(..): reconstructing file: 10% |██        | 1.80GB / 18.0GB, 55.0MB/s\x1b[Asplit_files/text_encoders/mistral_3_smal(..): downloading bytes: ██▎ | 0.53GB, 82.2MB/s\rsplit_files/text_encoders/mistral_3_smal(..): reconstructing file: 13% |███▍      | 2.01GB / 18.0GB, 68.1MB/s";

    const parsed = parseConsoleLogs([dirty]);
    assert.equal(parsed.length, 2);
    assert.equal(parsed[0].text.includes("\x1b"), false);
    assert.equal(parsed[0].text.includes("[A"), false);
    assert.equal(
      parsed[0].progressKey,
      "xet:split_files/text_encoders/mistral_3_smal(..): reconstructing file:",
    );
    assert.match(parsed[0].text, /13% \[#---------\] 2\.01GB \/ 18\.0GB, 68\.1MB\/s/);
    assert.equal(
      parsed[1].progressKey,
      "xet:split_files/text_encoders/mistral_3_smal(..): downloading bytes:",
    );
    assert.equal(
      parsed[1].text,
      "split_files/text_encoders/mistral_3_smal(..): downloading bytes: 0.53GB, 82.2MB/s",
    );
  });

  it("updates matching tqdm and hf_xet lines in place within the ring buffer", () => {
    let logs: string[] = ["Starting backend..."];
    logs = appendRawConsoleLog(logs, "[stderr] Downloading: 10%|██        | 1/10");
    logs = appendRawConsoleLog(logs, "[stderr] Downloading: 50%|█████     | 5/10");
    logs = appendRawConsoleLog(logs, "[stderr] Downloading: 100%|██████████| 10/10");
    assert.equal(logs.length, 2);
    assert.match(logs[1], /100%\|/);

    const entries = parseConsoleLogs(logs);
    assert.equal(entries.length, 2);
    assert.equal(entries[0].level, "info");
    assert.equal(entries[1].level, "success");
    assert.equal(entries[1].text, "Downloading: 100%[##########] 10/10");
  });

  it("classifies errors, warnings, success, progress, and normal stderr info accurately", () => {
    assert.equal(classifyConsoleLine("Traceback (most recent call last):", "stderr"), "error");
    assert.equal(classifyConsoleLine("RuntimeError: out of memory", "stderr"), "error");
    assert.equal(classifyConsoleLine("WARNING: model weights not verified", "stderr"), "warn");
    assert.equal(
      classifyConsoleLine(
        'INFO:     127.0.0.1:51234 - "GET /api/v1/health HTTP/1.1" 200',
        "stderr",
      ),
      "info",
    );
    assert.equal(
      classifyConsoleLine('RF_SERVER_READY {"url":"http://127.0.0.1:7860"}', "stdout"),
      "success",
    );
    assert.equal(extractProgressKey("Fetching files: 40%|████      | 2/5"), "tqdm:Fetching files");
    assert.equal(splitTerminalChunks("\x1b[2K\r   \n").length, 0);
    assert.equal(
      normalizeProgressText("Loading: 60%|██████    | 3/5"),
      "Loading: 60%[######----] 3/5",
    );
    assert.equal(hasExplicitWarnPrefix("WARNING:root:Error while calling comfy_entrypoint"), true);
    assert.equal(hasExplicitWarnPrefix("DeprecationWarning: deprecated api"), false);
    assert.equal(hasExplicitErrorPrefix("ERROR: failed to bind"), true);
    assert.equal(hasExplicitErrorPrefix("RuntimeError: bad shape"), false);
  });
});

describe("consoleSource", () => {
  it("sorts lines into the console's sources", () => {
    const cases: Array<[string, boolean, string]> = [
      ["Create engine: downloading qwen.safetensors for the ComfyUI template", false, "downloads"],
      ["audio.cpp: loading kokoro", false, "audiocpp"],
      ["llama.cpp server listening on 127.0.0.1", false, "llm"],
      ["Requested to load AutoencoderKL", false, "comfy"],
      ["Image attention: pytorch", false, "comfy"],
      [" 40%|####      | 12/30 [00:04<00:06,  2.95it/s]", true, "generation"],
      ["Starting backend server...", false, "other"],
    ];
    for (const [text, progress, source] of cases) {
      assert.equal(consoleSource(text, progress), source, text);
    }
  });
});
