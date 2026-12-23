import { Brush, Eraser, Expand, Maximize2, Scissors, Sparkles, Wand2 } from "lucide-react";
import { ToolToggle } from "@/components/editor/ToolField";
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
      <h2 className="rf-heading">{t("What do you want to do?")}</h2>
      <div className="grid grid-cols-2 gap-1.5">
        {EDIT_TASKS.map((item) => {
          const Icon = ICONS[item.id];
          const chosen = task?.id === item.id;
          return (
            <ToolToggle
              key={item.id}
              pressed={chosen}
              title={t(item.hint)}
              onClick={() => onPick(item)}
              className="flex min-h-10 items-center gap-2 text-left"
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span>{t(item.label)}</span>
            </ToolToggle>
          );
        })}
      </div>
      {task && <p className="rf-hint">{t(task.hint)}</p>}
    </div>
  );
}
