import React, { useEffect, useLayoutEffect, useRef } from "react";
import {
  AlertCircle,
  ArrowRight,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Square,
  Undo2,
} from "lucide-react";
import { PastedSetupBar } from "@/components/workspace/PastedSetupBar";
import { useI18n } from "@/i18n/useI18n";
import { revealField } from "@/lib/revealField";
import { isStopShortcut } from "@/lib/shortcuts";
import type { DerivedCapabilities, ValidationIssue } from "@/lib/workspaceCapabilities";

/** What to type, by what the model does. */
function placeholderFor(caps: DerivedCapabilities, audioTask: string | undefined): string {
  if (caps.isAudioCpp) {
    switch (audioTask) {
      case "music":
        return "Describe the music: genre, instruments, mood, tempo...";
      case "sfx":
        return "Describe the sound: what it is, where, how close...";
      case "design":
        return "Type the words to speak; describe the voice in the model's settings...";
      default:
        return "Type the words to speak...";
    }
  }
  if (caps.workspace === "audio") return "Describe genre, instruments, mood, or sound...";
  if (caps.workspace === "video") return "Describe the clip: scene, subject, motion, camera...";
  if (caps.workspace === "3d") return "Describe the 3D subject or materials...";
  return "Describe the image you want...";
}

/** Whether a modal layer (a dialog, a lightbox) is open above the page. */
function modalOpen(): boolean {
  return Boolean(document.querySelector('[role="dialog"][aria-modal="true"]'));
}

const MAX_LINES = 10;

export const PromptDock: React.FC<{
  caps: DerivedCapabilities;
  /** The audio.cpp task (tts, design, music, sfx), for the prompt's wording. */
  audioTask?: string;
  /** Multi-speaker models: how to write the dialogue ([S1] ..., Speaker 1: ...). */
  dialogueExample?: string | null;
  promptHint?: string | null;
  prompt: string;
  negativePrompt: string;
  onPromptChange: (value: string) => void;
  onNegativePromptChange: (value: string) => void;
  validationIssues: ValidationIssue[];
  isRunning: boolean;
  submitting: boolean;
  /** The model's settings failed to load: shown with Retry, and Generate waits. */
  configProblem?: { message: string; onRetry: () => void } | null;
  /** The settings for the current pick are still loading (Generate waits for them). */
  configLoading?: boolean;
  onGenerate: () => void;
  onStop: () => void;
  /** The running job is paused; with onPauseToggle the dock offers Pause/Resume. */
  isPaused?: boolean;
  onPauseToggle?: () => void;
  /** One Button writes every image's prompt; this turns it off. */
  onStopRandomPrompt?: () => void;
  /** A tool replaced the prompt; this brings the one before it back. */
  onUndoPrompt?: () => void;
}> = ({
  caps,
  audioTask,
  dialogueExample,
  promptHint,
  prompt,
  negativePrompt,
  onPromptChange,
  onNegativePromptChange,
  validationIssues,
  isRunning,
  submitting,
  configProblem = null,
  configLoading = false,
  onGenerate,
  onStop,
  isPaused = false,
  onPauseToggle,
  onStopRandomPrompt,
  onUndoPrompt,
}) => {
  const { t } = useI18n();
  const issue = validationIssues[0] || null;
  const blocked = Boolean(issue) || Boolean(configProblem);
  const canGenerate = !submitting && !blocked && !isRunning;
  const textRef = useRef<HTMLTextAreaElement>(null);

  // The prompt box grows with its text, up to MAX_LINES, then scrolls.
  useLayoutEffect(() => {
    const box = textRef.current;
    if (!box) return;
    box.style.height = "auto";
    const line = parseFloat(getComputedStyle(box).lineHeight) || 20;
    const chrome = box.offsetHeight - box.clientHeight + 16;
    box.style.height = `${Math.min(box.scrollHeight, line * MAX_LINES + chrome)}px`;
  }, [prompt, caps.supportsPrompt]);

  const run = () => {
    if (isRunning || submitting || configProblem) return;
    // A blocked Generate takes the user to what is missing.
    if (issue) revealField(issue.field);
    else onGenerate();
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      // Held keys, text being composed (IME) and anything under a dialog are left alone.
      if (e.repeat || e.isComposing || modalOpen()) return;
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        if (!isRunning) run();
      } else if (isRunning && isStopShortcut(e)) {
        onStop();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  return (
    <div className="rf-panel rounded-xl p-2.5 flex flex-col sm:flex-row gap-2.5 shrink-0">
      {caps.supportsPrompt ? (
        <div className="flex-1 flex flex-col gap-1.5 min-w-0">
          <textarea
            ref={textRef}
            data-rf-field="prompt"
            value={prompt}
            onChange={(e) => onPromptChange(e.target.value)}
            placeholder={
              promptHint
                ? t(promptHint)
                : dialogueExample
                  ? `${t("Write the dialogue with speaker tags, e.g.")} ${dialogueExample}`
                  : t(placeholderFor(caps, audioTask))
            }
            aria-label={t("Prompt")}
            rows={3}
            className="rf-input w-full px-3 py-2 text-sm leading-5 resize-none overflow-y-auto"
          />
          {onUndoPrompt && (
            <button
              type="button"
              onClick={onUndoPrompt}
              className="self-start flex items-center gap-1 text-xs text-[var(--rf-accent)] hover:underline cursor-pointer"
            >
              <Undo2 aria-hidden className="w-3.5 h-3.5" />
              {t("Undo prompt change")}
            </button>
          )}
          {onStopRandomPrompt && (
            <div className="flex items-center gap-2 text-xs text-[var(--rf-text-muted)]">
              <span className="min-w-0">
                {t("One Button writes a new prompt for every image; the typed prompt is not used.")}
              </span>
              <button
                type="button"
                onClick={onStopRandomPrompt}
                className="shrink-0 text-[var(--rf-accent)] hover:underline cursor-pointer"
              >
                {t("Turn off")}
              </button>
            </div>
          )}
          {caps.workspace === "images" && <PastedSetupBar prompt={prompt} />}
          {caps.supportsNegative && (
            <input
              type="text"
              value={negativePrompt}
              onChange={(e) => onNegativePromptChange(e.target.value)}
              placeholder={t("Negative prompt (optional)")}
              aria-label={t("Negative prompt")}
              className="rf-input w-full px-3 py-1.5 text-xs"
            />
          )}
        </div>
      ) : (
        <div className="flex-1 flex items-center gap-2 px-2 text-xs text-[var(--rf-text-muted)]">
          {configProblem ? (
            // A failed load is not a missing input: say which it is.
            <span>{t("This model's settings did not load, so it cannot run yet.")}</span>
          ) : issue ? (
            <span>{t("Add the inputs this model needs, then Generate.")}</span>
          ) : (
            <span>{t("Ready to generate from your selected inputs.")}</span>
          )}
        </div>
      )}

      <div className="flex flex-col justify-center gap-1.5 sm:w-32 xl:w-40 2xl:w-44 shrink-0">
        {configProblem && !isRunning && (
          <div role="alert" className="text-[0.6875rem] leading-tight text-[var(--rf-text-muted)]">
            <div className="flex items-start gap-1">
              <AlertCircle className="w-3.5 h-3.5 text-[var(--rf-danger)] shrink-0 mt-px" />
              <span className="flex-1" title={configProblem.message}>
                {t("This model's settings did not load.")}
              </span>
            </div>
            <button
              type="button"
              onClick={configProblem.onRetry}
              className="mt-1 text-[var(--rf-accent)] hover:underline flex items-center gap-1 cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              {t("Retry")}
            </button>
          </div>
        )}
        {!configProblem && configLoading && !isRunning && !issue && (
          <span
            role="status"
            className="text-[0.6875rem] leading-tight text-[var(--rf-text-dim)] flex items-center gap-1"
          >
            <Loader2 className="w-3 h-3 animate-spin" />
            {t("Loading this model's settings…")}
          </span>
        )}
        {issue && !configProblem && !isRunning && (
          <button
            type="button"
            onClick={() => revealField(issue.field)}
            className="text-left text-[0.6875rem] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] flex items-start gap-1 leading-tight cursor-pointer group"
          >
            <AlertCircle className="w-3.5 h-3.5 text-[var(--rf-accent)] shrink-0 mt-px" />
            <span className="flex-1">{t(issue.message, issue.vars)}</span>
            <ArrowRight className="w-3 h-3 shrink-0 mt-px opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100" />
          </button>
        )}
        {isRunning ? (
          <>
            <button
              type="button"
              onClick={onStop}
              title={t("Stop (Esc)")}
              className="w-full py-2.5 rounded-lg bg-[var(--rf-danger)] text-[#141414] font-semibold text-sm flex items-center justify-center gap-2 hover:opacity-90 cursor-pointer"
            >
              <Square className="w-4 h-4 fill-current" />
              <span>{t("Stop")}</span>
            </button>
            {onPauseToggle && (
              <button
                type="button"
                onClick={onPauseToggle}
                aria-pressed={isPaused}
                title={
                  isPaused
                    ? t("Continue from where it paused")
                    : t("Hold at the next step; models stay loaded")
                }
                className="rf-btn-secondary w-full py-1.5 rounded-lg text-xs flex items-center justify-center gap-1.5 cursor-pointer"
              >
                {isPaused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
                <span>{isPaused ? t("Resume") : t("Pause")}</span>
              </button>
            )}
          </>
        ) : (
          <button
            type="button"
            onClick={run}
            aria-disabled={!canGenerate}
            title={
              configProblem
                ? t("This model's settings did not load.")
                : issue
                  ? t(issue.message, issue.vars)
                  : t("Generate (Ctrl+Enter)")
            }
            className={`w-full py-2.5 rf-btn-primary text-sm flex items-center justify-center gap-2 ${
              canGenerate ? "" : "opacity-50"
            }`}
          >
            <Play className="w-4 h-4 fill-current" />
            <span>{t("Generate")}</span>
          </button>
        )}
        {caps.supportsPrompt && !issue && (
          <span
            className="hidden sm:block text-center text-[0.625rem] leading-tight text-[var(--rf-text-dim)]"
            title={caps.isImage ? t("A line with --- starts another prompt") : undefined}
          >
            {isRunning ? t("Esc stops") : t("Ctrl+Enter generates")}
          </span>
        )}
      </div>
    </div>
  );
};
