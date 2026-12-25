import { useMemo } from "react";
import { invokeTauri, isTauri, mediaUrl, pickFolder } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import {
  canReveal,
  copyText,
  failedName,
  fileName,
  revealResult,
  saveBytes,
  saveResult,
  saveResults,
  type ActionBridge,
  type ResultFile,
} from "@/lib/resultActions";
import { writeClipboard } from "@/lib/clipboard";
import { useAppStore } from "@/stores/useAppStore";

/** The app's result actions, with their messages: a success message only after
 * the action really happened, and the reason when it did not. */
export function useResultActions() {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const remoteBackend = useAppStore((s) => s.backend.is_remote);

  const bridge = useMemo<ActionBridge>(
    () => ({
      tauri: isTauri(),
      remoteBackend,
      invoke: (cmd, args, options) =>
        invokeTauri(cmd, args as Record<string, unknown> | Uint8Array, options),
      saveDialog: async (defaultName) => {
        const { save } = await import("@tauri-apps/plugin-dialog");
        return (await save({ defaultPath: defaultName })) ?? null;
      },
      folderDialog: () => pickFolder(),
      fetchBytes: async (url) => {
        const response = await fetch(mediaUrl(url));
        if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
        return new Uint8Array(await response.arrayBuffer());
      },
      browserDownload: (url, name) => {
        const link = document.createElement("a");
        link.href = url.startsWith("blob:") ? url : mediaUrl(url);
        link.download = name;
        document.body.appendChild(link);
        link.click();
        link.remove();
      },
      writeClipboard,
    }),
    [remoteBackend],
  );

  return {
    canReveal: canReveal(bridge),
    /** Save As in the desktop app; a download in a browser. */
    save: async (file: ResultFile) => {
      try {
        const outcome = await saveResult(file, bridge);
        if (outcome === "saved") pushToast("success", t("Saved {name}", { name: fileName(file) }));
      } catch (err) {
        pushToast(
          "error",
          t("Could not save {name}: {reason}", {
            name: fileName(file),
            reason: t(err instanceof Error ? err.message : String(err)),
          }),
        );
      }
    },
    /** Copies of several files: into one folder in the desktop app, downloads in a browser. */
    saveMany: async (files: ResultFile[]) => {
      try {
        const outcome = await saveResults(files, bridge);
        if (!outcome) return;
        if (bridge.tauri && outcome.saved)
          pushToast("success", t("Saved files: {count}", { count: outcome.saved }));
        if (outcome.failed.length)
          pushToast(
            "error",
            t("Could not save {name}: {reason}", {
              name: failedName(outcome.failed),
              reason: t(outcome.failed[0].reason),
            }),
          );
      } catch (err) {
        pushToast("error", err instanceof Error ? err.message : String(err));
      }
    },
    /** Save bytes made in the page under a suggested name. */
    saveBytes: async (bytes: Uint8Array, name: string) => {
      try {
        const outcome = await saveBytes(bytes, name, bridge);
        if (outcome === "saved") pushToast("success", t("Saved {name}", { name }));
      } catch (err) {
        pushToast(
          "error",
          t("Could not save {name}: {reason}", {
            name,
            reason: err instanceof Error ? err.message : String(err),
          }),
        );
      }
    },
    reveal: async (file: ResultFile) => {
      try {
        await revealResult(file, bridge);
      } catch (err) {
        pushToast("error", t(err instanceof Error ? err.message : String(err)));
      }
    },
    copy: async (text: string, done = "Copied") => {
      if (await copyText(text, bridge)) pushToast("success", t(done));
      else pushToast("error", t("Could not copy to the clipboard."));
    },
  };
}
