import React, { useEffect } from "react";
import { AlertCircle, Play, Square } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import type { DerivedCapabilities, ValidationIssue } from "@/lib/workspaceCapabilities";
import { isStopShortcut } from "@/lib/shortcuts";

export const PromptDock: React.FC<{
  caps: DerivedCapabilities;
  prompt: string;
  negativePrompt: string;
  onPromptChange: (value: string) => void;
  onNegativePromptChange: (value: string) => void;
  validationIssues: ValidationIssue[];
  isRunning: boolean;
  submitting: boolean;
  onGenerate: () => void;
  onStop: () => void;
}> = ({
  caps,
  prompt,
  negativePrompt,
  onPromptChange,
  onNegativePromptChange,
  validationIssues,
  isRunning,
  submitting,
  onGenerate,
  onStop,
}) => {
  const { t } = useI18n();
  const blockedReason = validationIssues[0]?.message || null;
  const canGenerate = !submitting && !blockedReason;

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        if (canGenerate && !isRunning) onGenerate();
      } else if (isRunning && isStopShortcut(e)) {
        onStop();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [canGenerate, isRunning, onGenerate, onStop]);

  const positivePlaceholder = caps.isAudioCpp
    ? t("Enter text or script to synthesize...")
    : caps.workspace === "audio"
      ? t("Describe genre, instruments, mood, or sound...")
      : caps.workspace === "video"
        ? t("Describe the clip, motion, and scene... (Ctrl+Enter to generate)")
        : caps.workspace === "3d"
          ? t("Describe the 3D subject or materials...")
          : t(
              "Type prompt here... (Use --- on its own line for batch prompts, or Ctrl+Enter to generate)",
            );

  return (
    <div className="rf-panel rounded-xl p-2.5 flex flex-col sm:flex-row gap-2.5 shrink-0">
      {caps.supportsPrompt ? (
        <div className="flex-1 flex flex-col gap-1.5 min-w-0">
          <textarea
            value={prompt}
            onChange={(e) => onPromptChange(e.target.value)}
            placeholder={positivePlaceholder}
            rows={caps.supportsNegative ? 2 : 3}
            className="rf-input w-full px-3 py-2 text-sm resize-y min-h-[2.75rem]"
          />
          {caps.supportsNegative && (
            <input
              type="text"
              value={negativePrompt}
              onChange={(e) => onNegativePromptChange(e.target.value)}
              placeholder={t("Negative prompt (optional)")}
              className="rf-input w-full px-3 py-1.5 text-xs"
            />
          )}
        </div>
      ) : (
        <div className="flex-1 flex items-center gap-2 px-2 text-xs text-[var(--rf-text-muted)]">
          {blockedReason ? (
            <>
              <AlertCircle className="w-4 h-4 text-[var(--rf-accent)] shrink-0" />
              <span>{t(blockedReason)}</span>
            </>
          ) : (
            <span>{t("Ready to generate from your selected inputs.")}</span>
          )}
        </div>
      )}

      <div className="flex flex-col justify-center gap-1.5 sm:w-40 shrink-0">
        {blockedReason && caps.supportsPrompt && !isRunning && (
          <div className="text-[0.6875rem] text-[var(--rf-text-muted)] flex items-start gap-1 leading-tight">
            <AlertCircle className="w-3.5 h-3.5 text-[var(--rf-accent)] shrink-0 mt-0.5" />
            <span>{t(blockedReason)}</span>
          </div>
        )}
        {isRunning ? (
          <button
            type="button"
            onClick={onStop}
            className="w-full py-2.5 rounded-lg bg-[var(--rf-danger)] text-[#141414] font-semibold text-sm flex items-center justify-center gap-2 hover:opacity-90 cursor-pointer"
          >
            <Square className="w-4 h-4 fill-current" />
            <span>{t("Stop")}</span>
          </button>
        ) : (
          <button
            type="button"
            onClick={onGenerate}
            disabled={!canGenerate}
            title={blockedReason ? t(blockedReason) : undefined}
            className="w-full py-2.5 rf-btn-primary text-sm flex items-center justify-center gap-2 disabled:opacity-50"
          >
            <Play className="w-4 h-4 fill-current" />
            <span>{t("Generate")}</span>
          </button>
        )}
      </div>
    </div>
  );
};
