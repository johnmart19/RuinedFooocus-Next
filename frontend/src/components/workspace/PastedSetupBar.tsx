import React, { useState } from "react";
import { ClipboardPaste, Loader2 } from "lucide-react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { hasGenerationSettings } from "@/lib/generationText";
import { useAppStore } from "@/stores/useAppStore";

/** Offered when the prompt holds the generation parameters Civitai, Forge and A1111
 * copy as one text: sets the prompt, negative prompt, size, seed, model and sampler. */
export const PastedSetupBar: React.FC<{ prompt: string }> = ({ prompt }) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const replayInCreate = useAppStore((s) => s.replayInCreate);
  const [busy, setBusy] = useState(false);
  if (!hasGenerationSettings(prompt)) return null;

  const use = async () => {
    setBusy(true);
    try {
      const res = await apiFetch<{
        setup: Record<string, unknown>;
        missing_model: string | null;
      }>("/api/v1/generation/replay", {
        method: "POST",
        body: JSON.stringify({ text: prompt }),
      });
      replayInCreate({ ...res.setup, from_result: true, pasted: true });
      if (res.missing_model) {
        pushToast(
          "info",
          t(
            "{name} is not installed. The prompt, size and seed were set; the current model keeps its own steps and sampler.",
            { name: res.missing_model },
          ),
        );
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("The settings were not applied."));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      role="status"
      className="flex flex-wrap items-center gap-2 text-xs text-[var(--rf-text-muted)]"
    >
      <span className="flex-1 min-w-40">{t("This text includes generation settings.")}</span>
      <button
        type="button"
        disabled={busy}
        onClick={() => void use()}
        className="rf-btn-secondary px-2.5 py-1 flex items-center gap-1.5 cursor-pointer"
      >
        {busy ? (
          <Loader2 className="w-3.5 h-3.5 animate-spin" />
        ) : (
          <ClipboardPaste className="w-3.5 h-3.5" />
        )}
        {t("Use these settings")}
      </button>
    </div>
  );
};
