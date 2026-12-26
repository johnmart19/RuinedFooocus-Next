import { useState, type Dispatch, type SetStateAction } from "react";
import { apiFetch } from "@/api/client";
import type { ChatModelItem } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** The drafter chosen for the shown model, and the measurement that finds the fastest. */
export function useDrafters(
  model: ChatModelItem | undefined,
  choices: Record<string, string>,
  setChoices: Dispatch<SetStateAction<Record<string, string>>>,
  refreshModels: () => Promise<void>,
) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const drafterChoice = (model && choices[model.name]) || "Auto";
  const chooseDrafter = async (value: string) => {
    if (!model) return;
    const next = { ...choices, [model.name]: value };
    setChoices(next);
    try {
      await apiFetch("/api/v1/settings", {
        method: "PUT",
        body: JSON.stringify({ values: { llm_drafter_choice: next } }),
      });
      pushToast("info", t("Drafter saved: it is used the next time this model loads."));
    } catch (error) {
      pushToast("error", error instanceof Error ? error.message : t("Could not save the drafter."));
    }
  };

  const [benchRunning, setBenchRunning] = useState(false);
  const findFastest = async () => {
    if (!model) return;
    setBenchRunning(true);
    try {
      await apiFetch("/api/v1/chat/drafter-benchmark", {
        method: "POST",
        body: JSON.stringify({ model: model.name }),
      });
      pushToast("info", t("Measuring drafters: Chat is unloaded until this ends."));
      type Bench = {
        running: boolean;
        error?: string | null;
        result?: {
          best: string;
          results: Array<{
            choice: string;
            label: string;
            tokens_per_second?: number;
            failed?: boolean;
          }>;
        } | null;
      };
      let state: Bench = { running: true };
      while (state.running) {
        await new Promise((resolve) => setTimeout(resolve, 2000));
        state = await apiFetch<Bench>("/api/v1/chat/drafter-benchmark");
      }
      if (state.error || !state.result) {
        pushToast("error", state.error || t("The measurement did not finish."));
        return;
      }
      const summary = state.result.results
        .map((row) =>
          row.failed ? `${row.label}: -` : `${row.label}: ${row.tokens_per_second} tok/s`,
        )
        .join(", ");
      const best =
        state.result.best === "None"
          ? t("No drafter")
          : (state.result.results.find((row) => row.choice === state.result!.best)?.label ??
            state.result.best);
      pushToast("success", t("Fastest: {best} ({summary})", { best, summary }));
      setChoices((prev) => ({ ...prev, [model.name]: state.result!.best }));
      await refreshModels();
    } catch (error) {
      pushToast("error", error instanceof Error ? error.message : t("Could not measure."));
    } finally {
      setBenchRunning(false);
    }
  };

  return { choice: drafterChoice, choose: chooseDrafter, measuring: benchRunning, findFastest };
}
