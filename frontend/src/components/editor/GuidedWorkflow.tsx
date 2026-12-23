import { Check, SkipForward, X } from "lucide-react";
import type { EditorSnapshot } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";

export interface GuidedStart {
  workflow: string;
  background?: string;
}

const CUT = "Remove background";
const REFINE = ["Refine with prompt", "Upscale result"];
const WORKFLOWS: Array<{ label: string; steps: string[]; start: GuidedStart }> = [
  {
    label: "New background, then refine and upscale",
    steps: [CUT, "Place on new background", ...REFINE],
    start: { workflow: "background_refine_upscale" },
  },
  {
    label: "Background from a prompt, then refine and upscale",
    steps: [CUT, "Generate a background", "Place on new background", ...REFINE],
    start: { workflow: "background_refine_upscale", background: "prompt" },
  },
  { label: "Refine and upscale", steps: REFINE, start: { workflow: "refine_upscale" } },
];

/** What a guided workflow does, and a button to start each. */
export function GuidedStarts({
  disabled,
  onStart,
}: {
  disabled: boolean;
  onStart: (start: GuidedStart) => void;
}) {
  const { t } = useI18n();
  return (
    <>
      <p className="rf-hint">
        {t("Several tools in a row: the right one opens for each step, and you press Run.")}
      </p>
      {WORKFLOWS.map(({ label, steps, start }) => (
        <button
          key={label}
          type="button"
          disabled={disabled}
          onClick={() => onStart(start)}
          className="rf-btn-secondary block w-full cursor-pointer px-3 py-2 text-left"
        >
          <span className="block text-xs font-medium">{t(label)}</span>
          <span className="rf-hint block">{steps.map((step) => t(step)).join(" → ")}</span>
        </button>
      ))}
    </>
  );
}

/** The running guided workflow: which step it is at, what to do now, and the way out. */
export function GuidedProgress({
  state,
  disabled,
  onSkip,
  onEnd,
}: {
  state: NonNullable<EditorSnapshot["guided_workflow"]>;
  disabled: boolean;
  onSkip: () => void;
  onEnd: () => void;
}) {
  const { t } = useI18n();
  return (
    <section
      aria-label={t("Guided workflow")}
      className="space-y-2.5 border-b border-[var(--rf-border)] pb-4"
    >
      <h2 className="rf-heading">{t("Guided workflow")}</h2>
      <ol className="space-y-1">
        {state.steps.map((step, i) => {
          const done = i < state.current_step;
          const now = i === state.current_step;
          return (
            <li
              key={step.id}
              aria-current={now ? "step" : undefined}
              className={`flex items-center gap-2 rounded-lg px-2 py-1 text-xs ${
                now
                  ? "bg-[var(--rf-accent-soft)] font-medium text-[var(--rf-accent-text)]"
                  : "text-[var(--rf-text-muted)]"
              }`}
            >
              <span className="grid h-5 w-5 shrink-0 place-items-center tabular-nums">
                {done ? <Check className="h-3.5 w-3.5 text-[var(--rf-success)]" /> : i + 1}
              </span>
              {t(step.label)}
            </li>
          );
        })}
      </ol>
      <p className="rf-hint">{t("Check the settings below, then press Run.")}</p>
      <div className="flex gap-2">
        <button
          type="button"
          disabled={disabled}
          onClick={onSkip}
          className="rf-btn-secondary flex h-8 flex-1 cursor-pointer items-center justify-center gap-1.5 text-xs"
        >
          <SkipForward className="h-3.5 w-3.5" />
          {t("Skip")}
        </button>
        <button
          type="button"
          disabled={disabled}
          onClick={onEnd}
          className="rf-btn-ghost flex h-8 flex-1 cursor-pointer items-center justify-center gap-1.5 text-xs"
        >
          <X className="h-3.5 w-3.5" />
          {t("End workflow")}
        </button>
      </div>
    </section>
  );
}
