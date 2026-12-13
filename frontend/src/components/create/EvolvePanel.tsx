import { useState } from "react";
import { Shuffle } from "lucide-react";
import { apiFetch } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

const METHODS = [
  { value: "words", label: "Words" },
  { value: "tokens", label: "Tokens" },
  { value: "one_button", label: "One Button" },
];

/** Prompt variations (Evolve): preview changed prompts, apply one or batch them all. */
export function EvolvePanel({
  prompt,
  checkpoint,
  onPrompt,
}: {
  prompt: string;
  checkpoint: string;
  onPrompt: (prompt: string) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [method, setMethod] = useState("words");
  const [strength, setStrength] = useState(10);
  const [count, setCount] = useState(3);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ candidates: string[]; batch_prompt: string } | null>(
    null
  );

  const preview = async () => {
    setBusy(true);
    try {
      setResult(
        await apiFetch("/api/v1/prompting/variations", {
          method: "POST",
          body: JSON.stringify({ prompt, mode: method, count, strength, checkpoint }),
        })
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="rf-panel rounded-xl p-3 space-y-2.5">
      <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
        {t("Prompt variations")}
      </div>
      <div>
        <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
          {t("Variation method")}
        </label>
        <RfSelect
          value={method}
          onChange={setMethod}
          options={METHODS.map((m) => ({ value: m.value, label: t(m.label) }))}
          size="sm"
          className="w-full"
        />
      </div>
      <div className="grid grid-cols-2 gap-2">
        <label className="text-[0.6875rem] text-[var(--rf-text-muted)]">
          {t("Variation strength %")} ({strength})
          <input
            type="range"
            min={0}
            max={100}
            value={strength}
            onChange={(e) => setStrength(Number(e.target.value))}
            className="w-full accent-[var(--rf-accent)]"
          />
        </label>
        <label className="text-[0.6875rem] text-[var(--rf-text-muted)]">
          {t("Variations")} ({count})
          <input
            type="range"
            min={1}
            max={8}
            value={count}
            onChange={(e) => setCount(Number(e.target.value))}
            className="w-full accent-[var(--rf-accent)]"
          />
        </label>
      </div>
      <button
        disabled={busy || !prompt.trim()}
        onClick={() => void preview()}
        className="rf-btn-secondary w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
      >
        <Shuffle className="w-3.5 h-3.5" />
        {t("Preview variations")}
      </button>
      {result && (
        <>
          {result.candidates.map((candidate, i) => (
            <div
              key={i}
              className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-2 text-[0.6875rem] space-y-1.5"
            >
              <div className="whitespace-pre-wrap">{candidate}</div>
              <button
                onClick={() => onPrompt(candidate)}
                className="text-[var(--rf-accent)] hover:underline cursor-pointer"
              >
                {t("Apply")}
              </button>
            </div>
          ))}
          <button
            onClick={() => {
              onPrompt(result.batch_prompt);
              pushToast("info", t("Each variation becomes one image when you generate."));
            }}
            className="rf-btn-secondary w-full py-1.5 text-xs cursor-pointer"
          >
            {t("Use all as a batch")}
          </button>
        </>
      )}
    </div>
  );
}
