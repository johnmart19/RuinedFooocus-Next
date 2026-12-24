import { useState } from "react";
import { Shuffle } from "lucide-react";
import { apiFetch } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

const METHODS = [
  { value: "words", label: "Similar words" },
  { value: "one_button", label: "Wilder ideas (One Button)" },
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
  const [strength, setStrength] = useState(30);
  const [count, setCount] = useState(3);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ candidates: string[]; batch_prompt: string } | null>(null);

  const preview = async () => {
    setBusy(true);
    try {
      setResult(
        await apiFetch("/api/v1/prompting/variations", {
          method: "POST",
          body: JSON.stringify({ prompt, mode: method, count, strength, checkpoint }),
        }),
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      setBusy(false);
    }
  };

  return (
    <CollapsibleSection title={t("Prompt variations")}>
      <label className="block">
        <span className="rf-label mb-1.5 block">{t("Variation method")}</span>
        <RfSelect
          value={method}
          onChange={setMethod}
          options={METHODS.map((m) => ({ value: m.value, label: t(m.label) }))}
          size="sm"
          className="w-full"
        />
      </label>
      <SliderNumberField
        label={t("Variation strength %")}
        value={strength}
        min={5}
        max={100}
        step={1}
        onChange={(next) => setStrength(Math.max(5, Math.min(100, Math.round(next))))}
      />
      <SliderNumberField
        label={t("Variations")}
        value={count}
        min={1}
        max={8}
        step={1}
        onChange={(next) => setCount(Math.max(1, Math.min(8, Math.round(next))))}
      />
      <button
        disabled={busy || !prompt.trim()}
        onClick={() => void preview()}
        className="rf-btn-secondary w-full min-h-8 py-1 text-[0.8125rem] flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
      >
        <Shuffle className="w-3.5 h-3.5" />
        {t("Preview variations")}
      </button>
      {result && (
        <>
          {result.candidates.map((candidate, i) => (
            <div
              key={i}
              className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-2 text-xs space-y-1.5"
            >
              <div className="whitespace-pre-wrap">{candidate}</div>
              <button
                onClick={() => onPrompt(candidate)}
                className="text-[var(--rf-accent-text)] hover:underline cursor-pointer"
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
            className="rf-btn-secondary w-full min-h-8 py-1 text-[0.8125rem] cursor-pointer"
          >
            {t("Use all as a batch")}
          </button>
        </>
      )}
    </CollapsibleSection>
  );
}
