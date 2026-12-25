import { useState } from "react";
import { ModelDialog } from "@/components/models/ModelDialog";
import { useI18n } from "@/i18n/useI18n";
import { type Question, useQuestion } from "@/lib/ask";

const TONES = {
  primary: "rf-btn-primary",
  danger: "rf-btn-danger",
  secondary: "rf-btn-secondary",
};
const BUTTON = "min-h-9 cursor-pointer px-3.5 text-[0.8125rem]";

/** The app's question box: what will happen, to what, and buttons that say it. */
export function AskDialog() {
  const open = useQuestion((state) => state.open);
  return open && <Box key={open.title + (open.text ?? "")} {...open} />;
}

function Box({
  title,
  text,
  items,
  field,
  keep,
  actions,
  answer,
}: Question & { answer: (value: string | null) => void }) {
  const { t } = useI18n();
  const [entered, setEntered] = useState(field?.value ?? "");
  // A password may begin or end with a space.
  const answered = field?.secret ? entered : entered.trim();
  const value = (action: string) => (field ? answered : action);
  return (
    <ModelDialog
      title={title}
      onClose={() => answer(null)}
      footer={
        <>
          {/* Cancel has the focus: Enter never deletes by accident. */}
          <button
            type="button"
            data-autofocus={field ? undefined : true}
            onClick={() => answer(null)}
            className={`rf-btn-secondary ${BUTTON}`}
          >
            {keep ? keep : actions.length ? t("Cancel") : t("Close")}
          </button>
          {actions.map((action) => (
            <button
              key={action.value}
              type="button"
              disabled={Boolean(field) && !entered.trim()}
              onClick={() => answer(value(action.value))}
              className={`${TONES[action.tone ?? "primary"]} ${BUTTON}`}
            >
              {action.label}
            </button>
          ))}
        </>
      }
    >
      {Boolean(items?.length) && (
        <ul className="max-h-64 divide-y divide-[var(--rf-border)] overflow-y-auto rounded-lg border border-[var(--rf-border)] px-3">
          {items?.map((item, index) => (
            <li key={`${item.name}-${index}`} className="py-2">
              <div className="flex items-baseline justify-between gap-3">
                <span className="min-w-0 break-all font-medium">{item.name}</span>
                <span className="rf-hint shrink-0 tabular-nums">{item.detail}</span>
              </div>
              {item.problem && <p className="text-xs text-[var(--rf-danger)]">{item.problem}</p>}
              {item.note && <p className="rf-hint">{item.note}</p>}
            </li>
          ))}
        </ul>
      )}
      {text && <p className="leading-relaxed whitespace-pre-line">{text}</p>}
      {field && (
        <label className="space-y-1">
          <span className="rf-label">{field.label}</span>
          <input
            data-autofocus
            type={field.secret ? "password" : "text"}
            autoComplete={field.secret ? "off" : undefined}
            value={entered}
            onChange={(event) => setEntered(event.target.value)}
            onKeyDown={(event) => {
              if (event.key !== "Enter" || !answered) return;
              event.preventDefault();
              answer(answered);
            }}
            className="rf-input min-h-9 w-full px-2.5 text-[0.8125rem]"
          />
        </label>
      )}
    </ModelDialog>
  );
}
