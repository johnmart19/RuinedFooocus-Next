import type { RefObject } from "react";
import { Download, Trash2, X } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";

const ACTION = "flex min-h-8 cursor-pointer items-center gap-1.5 px-3 text-xs";

/** How many files are selected, and what can be done with all of them. */
export function SelectionBar({
  box,
  count,
  busy,
  onSave,
  onDelete,
  onClear,
}: {
  box: RefObject<HTMLDivElement | null>;
  count: number;
  /** Saving or deleting. */
  busy: boolean;
  onSave: () => void;
  onDelete: () => void;
  onClear: () => void;
}) {
  const { t } = useI18n();
  const off = busy || count === 0;
  return (
    <div
      ref={box}
      role="toolbar"
      aria-label={t("Select")}
      className="flex flex-wrap items-center gap-2 border-b border-[var(--rf-border)] bg-[var(--rf-bg-panel)] px-4 py-2"
    >
      <span role="status" className="mr-auto text-xs tabular-nums">
        {t("Selected: {count}", { count })}
      </span>
      <button
        type="button"
        disabled={off}
        onClick={onSave}
        className={`rf-btn-secondary ${ACTION}`}
      >
        <Download className="h-3.5 w-3.5" />
        <span>{t("Save a copy")}</span>
      </button>
      <button
        type="button"
        disabled={off}
        onClick={onDelete}
        className={`rf-btn-secondary ${ACTION} text-[var(--rf-danger)]!`}
      >
        <Trash2 className="h-3.5 w-3.5" />
        <span>{t("Delete")}</span>
      </button>
      <button type="button" disabled={off} onClick={onClear} className={`rf-btn-ghost ${ACTION}`}>
        <X className="h-3.5 w-3.5" />
        <span>{t("Clear")}</span>
      </button>
    </div>
  );
}
