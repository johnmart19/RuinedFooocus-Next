import { useEffect, useRef } from "react";
import { mediaUrl } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { stepName, type HistoryStep } from "@/lib/editorTools";

/** The pictures from the original to the newest result; a click goes back or forward to one. */
export function EditHistory({
  steps,
  current,
  disabled,
  onGo,
}: {
  steps: HistoryStep[];
  /** Index of the picture on the canvas. */
  current: number;
  disabled: boolean;
  onGo: (index: number) => void;
}) {
  const { t } = useI18n();
  const shown = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    shown.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [current, steps.length]);

  return (
    <ol aria-label={t("Steps")} className="flex shrink-0 gap-2 overflow-x-auto p-0.5">
      {steps.map((step, i) => {
        const name =
          step.number === 0 ? t("Original") : `${step.number}. ${t(stepName(step.operation))}`;
        const here = i === current;
        return (
          <li key={step.id} className="shrink-0">
            <button
              ref={here ? shown : undefined}
              type="button"
              aria-current={here ? "step" : undefined}
              disabled={disabled}
              title={here ? name : t("Go to {name}", { name })}
              onClick={() => onGo(i)}
              className="group w-32 cursor-pointer space-y-1 text-left disabled:cursor-default"
            >
              <span
                className={`block h-14 overflow-hidden rounded-lg border-2 bg-[var(--rf-bg-input)] ${
                  here
                    ? "border-[var(--rf-accent)]"
                    : "border-[var(--rf-border)] group-hover:border-[var(--rf-text-dim)]"
                }`}
              >
                {step.url && (
                  <img
                    src={mediaUrl(step.url)}
                    alt=""
                    // Undone results are paler: they are ahead of the picture shown.
                    className={`h-full w-full object-cover ${
                      i > current ? "opacity-50 group-hover:opacity-100" : ""
                    }`}
                  />
                )}
              </span>
              <span
                className={`block truncate text-xs ${
                  here ? "font-medium text-[var(--rf-text)]" : "text-[var(--rf-text-dim)]"
                }`}
              >
                {name}
              </span>
            </button>
          </li>
        );
      })}
    </ol>
  );
}
