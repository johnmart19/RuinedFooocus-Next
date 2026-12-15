import { useState } from "react";
import { Sparkles } from "lucide-react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

interface Rewrite {
  prompt: string;
  aspect_ratio: string | null;
  follow_reference: number | null;
}

/** Qwen Image 2.1's official prompt rewriter, shown only for Qwen Image 2.1 models. */
export function QwenRewritePanel({
  prompt,
  onPrompt,
}: {
  prompt: string;
  onPrompt: (prompt: string) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [maxTokens, setMaxTokens] = useState(4096);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Rewrite | null>(null);
  const [previous, setPrevious] = useState<string | null>(null);

  const preview = async () => {
    setBusy(true);
    try {
      setResult(
        await apiFetch<Rewrite>("/api/v1/prompting/qwen-rewrite", {
          method: "POST",
          body: JSON.stringify({ prompt, max_tokens: maxTokens }),
        }),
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
        {t("Qwen Image 2.1 prompt enhancement")}
      </div>
      <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
        {t(
          "Uses Qwen's official rewriter for text-to-image or Native image edit. The first preview may download the 9.47 GB model for that mode.",
        )}
      </p>
      <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block">
        {t("Maximum rewrite tokens")} ({maxTokens})
        <input
          type="range"
          min={512}
          max={24000}
          step={64}
          value={maxTokens}
          onChange={(e) => setMaxTokens(Number(e.target.value))}
          className="w-full accent-[var(--rf-accent)]"
        />
      </label>
      <button
        disabled={busy || !prompt.trim()}
        onClick={() => void preview()}
        className="rf-btn-secondary w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
      >
        <Sparkles className={`w-3.5 h-3.5 ${busy ? "animate-pulse" : ""}`} />
        {t("Preview Qwen rewrite")}
      </button>
      {result && (
        <div className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-2 text-[0.6875rem] space-y-1.5">
          <div className="text-[var(--rf-text-muted)]">{t("Suggested prompt")}</div>
          <div className="whitespace-pre-wrap max-h-48 overflow-y-auto">{result.prompt}</div>
          {(result.aspect_ratio || result.follow_reference) && (
            <div className="text-[var(--rf-text-muted)]">
              {t("Suggested aspect ratio")}:{" "}
              {result.follow_reference
                ? t("Follow reference image {index}", { index: result.follow_reference })
                : result.aspect_ratio}
            </div>
          )}
          <div className="flex gap-3">
            <button
              onClick={() => {
                setPrevious(prompt);
                onPrompt(result.prompt);
              }}
              className="text-[var(--rf-accent)] hover:underline cursor-pointer"
            >
              {t("Apply rewrite")}
            </button>
            {previous !== null && (
              <button
                onClick={() => {
                  onPrompt(previous);
                  setPrevious(null);
                }}
                className="text-[var(--rf-text-muted)] hover:underline cursor-pointer"
              >
                {t("Undo rewrite")}
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
