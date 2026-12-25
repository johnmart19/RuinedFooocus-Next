import { useEffect } from "react";
import { invokeTauri, isTauri } from "@/api/client";
import { ask } from "@/lib/ask";
import { stillRunning } from "@/lib/stillRunning";
import { useAppStore } from "@/stores/useAppStore";

/** Closing the desktop app ends its backend, unlike closing a browser's tab: the window asks
 * the page, which names what would be lost. The window closes by itself when no answer
 * comes, or when its X is clicked again while the question is open (close_guard.rs). */
export function useCloseQuestion() {
  useEffect(() => {
    if (!isTauri()) return;
    let ended = false;
    let stop: (() => void) | undefined;
    const answer = (number: number, word: "shown" | "keep" | "close") =>
      invokeTauri("answer_close", { number, answer: word });
    void (async () => {
      const { listen } = await import("@tauri-apps/api/event");
      const unlisten = await listen<number>("close-asked", async ({ payload: number }) => {
        const state = useAppStore.getState();
        const t = (text: string) => state.messages[text] ?? text;
        const items = stillRunning(state, t);
        if (!items.length) return answer(number, "close");
        const choice = ask({
          title: t("Something is still running"),
          text: t("Closing RuinedFooocus stops it."),
          items,
          keep: t("Keep running"),
          actions: [{ value: "close", label: t("Close anyway"), tone: "danger" }],
        });
        await answer(number, "shown");
        await answer(number, (await choice) === "close" ? "close" : "keep");
      });
      if (ended) unlisten();
      else stop = unlisten;
    })();
    return () => {
      ended = true;
      stop?.();
    };
  }, []);
}
