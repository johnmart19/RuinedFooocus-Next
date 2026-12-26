import {
  Brush,
  Eraser,
  Expand,
  Maximize2,
  PersonStanding,
  Scissors,
  Sparkles,
  Wand2,
} from "lucide-react";
import { ReadyTools } from "@/components/editor/ReadyTools";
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
  figurine: PersonStanding,
};

/** "What do you want to do?": one click sets the tool, the brush and a fitting model. */
export function EditTasks({
  task,
  needsDownload,
  onPick,
}: {
  task: EditTask | null;
  /** Whether nothing installed can do it yet. */
  needsDownload: (task: EditTask) => boolean;
  onPick: (task: EditTask) => void;
}) {
  const { t } = useI18n();
  return (
    <div className="space-y-2">
      <h2 className="rf-heading">{t("What do you want to do?")}</h2>
      <ReadyTools
        tools={EDIT_TASKS.map((item) => ({
          id: item.id,
          label: t(item.label),
          icon: ICONS[item.id],
          hint: t(item.hint),
          missing: needsDownload(item),
        }))}
        chosen={task?.id ?? ""}
        onPick={(id) => onPick(EDIT_TASKS.find((item) => item.id === id)!)}
      />
      {task && <p className="rf-hint">{t(task.hint)}</p>}
    </div>
  );
}
