import { Brush, Eraser, Expand, Maximize2, Scissors, Sparkles, Wand2 } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import { EDIT_TASKS, type EditTask, type EditTaskId } from "@/lib/editTasks";

const ICONS: Record<EditTaskId, typeof Brush> = {
  part: Brush,
  whole: Wand2,
  remove: Eraser,
  redraw: Sparkles,
  extend: Expand,
  enlarge: Maximize2,
  cutout: Scissors,
};

/** "What do you want to do?": one click sets the tool, the brush and a fitting model. */
export function EditTasks({
  task,
  onPick,
}: {
  task: EditTask | null;
  onPick: (task: EditTask) => void;
}) {
  const { t } = useI18n();
  return (
    <div className="space-y-2">
      <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
        {t("What do you want to do?")}
      </div>
      <div className="grid grid-cols-2 gap-1.5">
        {EDIT_TASKS.map((item) => {
          const Icon = ICONS[item.id];
          const chosen = task?.id === item.id;
          return (
            <button
              key={item.id}
              type="button"
              aria-pressed={chosen}
              title={t(item.hint)}
              onClick={() => onPick(item)}
              className={`flex items-center gap-2 rounded-lg border px-2.5 py-2 text-xs text-left cursor-pointer transition-colors ${
                chosen
                  ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent-text)] font-medium"
                  : "bg-[var(--rf-bg-input)] border-[var(--rf-border)] hover:border-[var(--rf-accent)]"
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span>{t(item.label)}</span>
            </button>
          );
        })}
      </div>
      {task && <p className="text-xs text-[var(--rf-text-muted)]">{t(task.hint)}</p>}
    </div>
  );
}
