/**
 * What a user can do with a result file, the same everywhere (Create's stage,
 * the Editor, Gallery): save a copy, show it in its folder, copy text. What is
 * possible depends on where the app runs: the desktop app with its own backend
 * can reach the file directly; with a remote backend or in a browser the file
 * is on another machine, so it is downloaded instead and never "revealed".
 */

export interface ResultFile {
  /** The path on the backend's machine. */
  path: string;
  /** Where the page can fetch it. */
  url: string;
  filename?: string;
}

/** The platform hooks (a stand-in in tests). */
export interface ActionBridge {
  tauri: boolean;
  remoteBackend: boolean;
  invoke: (
    cmd: string,
    args?: unknown,
    options?: { headers: Record<string, string> },
  ) => Promise<unknown>;
  saveDialog: (defaultName: string) => Promise<string | null>;
  folderDialog: () => Promise<string | null>;
  fetchBytes: (url: string) => Promise<Uint8Array>;
  browserDownload: (url: string, filename: string) => void;
  writeClipboard: (text: string) => Promise<void>;
}

export type SaveOutcome = "saved" | "downloaded" | "cancelled";

export function fileName(file: ResultFile): string {
  return file.filename || file.path.split(/[\\/]/).pop() || "result";
}

/** Whether "Show in folder" can work: only when the file is on this machine. */
export function canReveal(bridge: Pick<ActionBridge, "tauri" | "remoteBackend">): boolean {
  return bridge.tauri && !bridge.remoteBackend;
}

/** Save a copy where the user chooses. Throws with the reason when writing fails. */
export async function saveResult(file: ResultFile, bridge: ActionBridge): Promise<SaveOutcome> {
  const name = fileName(file);
  if (!bridge.tauri) {
    bridge.browserDownload(file.url, name);
    return "downloaded";
  }
  const target = await bridge.saveDialog(name);
  if (!target) return "cancelled";
  if (bridge.remoteBackend || !file.path) {
    const bytes = await bridge.fetchBytes(file.url);
    await bridge.invoke("save_result_bytes", bytes, {
      headers: { "x-rf-path": encodeURIComponent(target) },
    });
  } else {
    await bridge.invoke("save_result_copy", { from: file.path, to: target });
  }
  return "saved";
}

/** A browser drops downloads that start all at once. */
const DOWNLOAD_GAP = 300;

/** Save copies of several files: the desktop app asks for one folder and never replaces a
 * file there; a browser downloads one after another. A file that fails stops no other;
 * null when no folder was chosen. */
export async function saveResults(
  files: ResultFile[],
  bridge: ActionBridge,
  gap = DOWNLOAD_GAP,
): Promise<{ saved: number; failed: Array<{ name: string; reason: string }> } | null> {
  const folder = bridge.tauri ? await bridge.folderDialog() : "";
  if (folder === null) return null;
  const failed: Array<{ name: string; reason: string }> = [];
  for (const [index, file] of files.entries()) {
    const name = fileName(file);
    try {
      if (!bridge.tauri) {
        if (index) await new Promise((resolve) => setTimeout(resolve, gap));
        bridge.browserDownload(file.url, name);
        continue;
      }
      const to = `${folder.replace(/[\\/]$/, "")}${folder.includes("\\") ? "\\" : "/"}${name}`;
      if (bridge.remoteBackend) {
        await bridge.invoke("save_result_bytes", await bridge.fetchBytes(file.url), {
          headers: { "x-rf-path": encodeURIComponent(to), "x-rf-keep": "1" },
        });
      } else {
        await bridge.invoke("save_result_copy", { from: file.path, to, keep: true });
      }
    } catch (err) {
      failed.push({ name, reason: err instanceof Error ? err.message : String(err) });
    }
  }
  return { saved: files.length - failed.length, failed };
}

/** The files that failed, as one name for a message: "a.png (+2)". */
export const failedName = (failed: Array<{ name: string }>): string =>
  failed[0].name + (failed.length > 1 ? ` (+${failed.length - 1})` : "");

/** Save bytes the page made (a WAV rendered from MIDI, an exported 3D model). */
export async function saveBytes(
  bytes: Uint8Array,
  name: string,
  bridge: ActionBridge,
): Promise<SaveOutcome> {
  if (!bridge.tauri) {
    const url = URL.createObjectURL(new Blob([bytes as BlobPart]));
    try {
      bridge.browserDownload(url, name);
    } finally {
      setTimeout(() => URL.revokeObjectURL(url), 30_000);
    }
    return "downloaded";
  }
  const target = await bridge.saveDialog(name);
  if (!target) return "cancelled";
  await bridge.invoke("save_result_bytes", bytes, {
    headers: { "x-rf-path": encodeURIComponent(target) },
  });
  return "saved";
}

export async function revealResult(file: ResultFile, bridge: ActionBridge): Promise<void> {
  if (!canReveal(bridge)) throw new Error("The file is on another computer.");
  await bridge.invoke("reveal_in_folder", { path: file.path });
}

/** Copy text; true only once the clipboard has it. */
export async function copyText(text: string, bridge: Pick<ActionBridge, "writeClipboard">) {
  try {
    await bridge.writeClipboard(text);
    return true;
  } catch {
    return false;
  }
}
