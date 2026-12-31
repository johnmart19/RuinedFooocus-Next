import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  Loader2,
  Minus,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Square,
  Undo2,
} from "lucide-react";
import { PastedSetupBar } from "@/components/workspace/PastedSetupBar";
import { PosePicker } from "@/components/workspace/PosePicker";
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
/** Whether the negative prompt stays open, for people who use it every time. */
const NEGATIVE_OPEN = "rf_negative_open";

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
  /** RF adds words to the negative prompt itself; without onAutoNegative it is not offered. */
  autoNegative?: boolean;
  onAutoNegative?: (value: boolean) => void;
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
  /** The prompt with a pose written in or taken out; without it poses are not offered. */
  onPose?: (prompt: string) => void;
}> = ({
  caps,
  audioTask,
  dialogueExample,
  promptHint,
  prompt,
  negativePrompt,
  onPromptChange,
  onNegativePromptChange,
  autoNegative = false,
  onAutoNegative,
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
  onPose,
}) => {
  const { t } = useI18n();
  const issue = validationIssues[0] || null;
  const blocked = Boolean(issue) || Boolean(configProblem);
  const canGenerate = !submitting && !blocked && !isRunning;
  const textRef = useRef<HTMLTextAreaElement>(null);
  const [negativeOpen, setNegativeOpen] = useState(
    () => localStorage.getItem(NEGATIVE_OPEN) === "1",
  );
  // What is set always shows: it changes the result.
  const negativeCounts = Boolean(negativePrompt) || (autoNegative && Boolean(onAutoNegative));
  const showNegative = caps.supportsNegative && (negativeOpen || negativeCounts);
  const toggleNegative = () => {
    localStorage.setItem(NEGATIVE_OPEN, showNegative ? "0" : "1");
    setNegativeOpen(!showNegative);
  };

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

  const status = configProblem ? (
    <div role="alert" className="flex items-center gap-1.5">
      <AlertCircle className="h-4 w-4 shrink-0 text-[var(--rf-danger)]" />
      <span title={configProblem.message}>
        {caps.supportsPrompt
          ? t("This model's settings did not load.")
          : t("This model's settings did not load, so it cannot run yet.")}
      </span>
      <button
        type="button"
        onClick={configProblem.onRetry}
        className="flex min-h-7 shrink-0 cursor-pointer items-center gap-1 px-1 text-[var(--rf-accent-text)] hover:underline"
      >
        <RotateCcw className="h-3 w-3" />
        {t("Retry")}
      </button>
    </div>
  ) : issue?.field === "config" || (configLoading && !issue) ? (
    <span role="status" className="flex items-center gap-1.5">
      <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
      {t("Loading this model's settings…")}
    </span>
  ) : issue ? (
    <button
      type="button"
      onClick={() => revealField(issue.field)}
      className="flex min-h-7 cursor-pointer items-center gap-1.5 text-left leading-snug hover:text-[var(--rf-text)]"
    >
      <AlertCircle className="h-4 w-4 shrink-0 text-[var(--rf-accent-text)]" />
      <span>{t(issue.message, issue.vars)}</span>
      <ArrowRight className="h-3.5 w-3.5 shrink-0" />
    </button>
  ) : caps.supportsPrompt ? (
    <span
      className="hidden whitespace-nowrap text-[var(--rf-text-dim)] xl:inline"
      title={caps.isImage ? t("A line with --- starts another prompt") : undefined}
    >
      {t("Ctrl+Enter generates")}
    </span>
  ) : (
    <span>{t("Ready to generate from your selected inputs.")}</span>
  );

  return (
    <div className="rf-panel @container shrink-0 space-y-2 rounded-xl p-3">
      {caps.supportsPrompt && (
        <>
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
            rows={4}
            className="rf-input block w-full resize-none overflow-y-auto px-3 py-2.5 text-[0.9375rem] leading-6"
          />
          {onStopRandomPrompt && (
            <div className="flex items-center gap-2 text-xs text-[var(--rf-text-muted)]">
              <span className="min-w-0">
                {t("One Button writes a new prompt for every image; the typed prompt is not used.")}
              </span>
              <button
                type="button"
                onClick={onStopRandomPrompt}
                className="min-h-6 shrink-0 cursor-pointer text-[var(--rf-accent-text)] hover:underline"
              >
                {t("Turn off")}
              </button>
            </div>
          )}
          {caps.workspace === "images" && <PastedSetupBar prompt={prompt} />}
          {showNegative && (
            <textarea
              value={negativePrompt}
              onChange={(e) => onNegativePromptChange(e.target.value)}
              placeholder={t("What should not appear, for example: text, blur, extra people")}
              aria-label={t("Negative prompt")}
              rows={2}
              className="rf-input block w-full resize-y px-3 py-1.5 text-[0.8125rem] leading-5"
            />
          )}
          {showNegative && onAutoNegative && (
            <label className="flex min-h-6 w-fit cursor-pointer items-center gap-2 text-[0.8125rem]">
              <input
                type="checkbox"
                checked={autoNegative}
                onChange={(e) => onAutoNegative(e.target.checked)}
              />
              <span title={t("Adds words against what does not suit your prompt.")}>
                {t("Automatic negative prompt")}
              </span>
            </label>
          )}
        </>
      )}

      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        {caps.supportsPrompt && caps.supportsNegative && (
          <button
            type="button"
            aria-expanded={showNegative}
            // With text in it, it stays: closing would hide something that counts.
            disabled={negativeCounts}
            onClick={toggleNegative}
            className="rf-btn-ghost -ml-1 flex min-h-8 cursor-pointer items-center gap-1.5 px-2 text-[0.8125rem] disabled:!opacity-100"
          >
            {!negativeCounts &&
              (showNegative ? (
                <Minus aria-hidden className="h-3.5 w-3.5" />
              ) : (
                <Plus aria-hidden className="h-3.5 w-3.5" />
              ))}
            {t("Negative prompt")}
          </button>
        )}
        {caps.supportsPrompt && onPose && !onStopRandomPrompt && (
          <PosePicker workspace={caps.workspace} prompt={prompt} onChange={onPose} />
        )}
        {caps.supportsPrompt && onUndoPrompt && (
          <button
            type="button"
            onClick={onUndoPrompt}
            className="rf-btn-ghost flex min-h-8 cursor-pointer items-center gap-1.5 px-2 text-[0.8125rem]"
          >
            <Undo2 aria-hidden className="h-3.5 w-3.5" />
            {t("Undo prompt change")}
          </button>
        )}
        <div
          className={`flex min-w-0 flex-1 text-xs text-[var(--rf-text-muted)] [overflow-wrap:anywhere] ${
            caps.supportsPrompt ? "justify-end" : ""
          } ${
            !isRunning && (issue || configLoading || configProblem || !caps.supportsPrompt)
              ? "@max-2xl:order-first @max-2xl:basis-full @max-2xl:justify-start @2xl:min-w-48"
              : "@max-2xl:hidden"
          }`}
        >
          {isRunning ? (
            <span className="hidden text-[var(--rf-text-dim)] sm:inline">{t("Esc stops")}</span>
          ) : (
            status
          )}
        </div>
        {isRunning ? (
          <>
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
                className="rf-btn-secondary flex min-h-10 cursor-pointer items-center justify-center gap-2 px-4 text-sm"
              >
                {isPaused ? <Play className="h-4 w-4" /> : <Pause className="h-4 w-4" />}
                <span>{isPaused ? t("Resume") : t("Pause")}</span>
              </button>
            )}
            <button
              type="button"
              onClick={onStop}
              title={t("Stop (Esc)")}
              className="rf-btn-danger flex min-h-10 min-w-36 cursor-pointer items-center justify-center gap-2 px-4 text-sm font-semibold"
            >
              <Square className="h-4 w-4 fill-current" />
              <span>{t("Stop")}</span>
            </button>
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
            className={`rf-btn-primary ml-auto flex min-h-10 min-w-36 cursor-pointer items-center justify-center gap-2 px-5 text-sm ${
              canGenerate ? "" : "opacity-50"
            }`}
          >
            <Play className="h-4 w-4 fill-current" />
            <span>{t("Generate")}</span>
          </button>
        )}
      </div>
    </div>
  );
};
