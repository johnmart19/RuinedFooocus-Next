import { ChevronRight, type LucideIcon } from "lucide-react";
import { useState } from "react";
import { ToolToggle } from "@/components/editor/ToolField";
import { useI18n } from "@/i18n/useI18n";

export interface ReadyTool {
  id: string;
  label: string;
  icon: LucideIcon;
  hint?: string;
  /** It cannot run yet: its model is not installed. */
  missing: boolean;
}

/** Tool buttons: those that work now, and the ones that need a download behind one line. */
export function ReadyTools({
  tools,
  chosen,
  onPick,
}: {
  tools: ReadyTool[];
  chosen: string;
  onPick: (id: string) => void;
}) {
  const { t } = useI18n();
  const [opened, setOpened] = useState(false);
  const ready = tools.filter((tool) => !tool.missing);
  const rest = tools.filter((tool) => tool.missing);
  // Open too when one of them is chosen (a link led here) or nothing works yet.
  const more = opened || ready.length === 0 || rest.some((tool) => tool.id === chosen);
  const grid = (list: ReadyTool[]) => (
    <div className="grid grid-cols-2 gap-1.5">
      {list.map(({ id, label, hint, icon: Icon }) => (
        <ToolToggle
          key={id}
          pressed={id === chosen}
          title={hint}
          onClick={() => onPick(id)}
          className="flex min-h-10 items-center gap-2 text-left"
        >
          <Icon className="h-4 w-4 shrink-0" />
          <span className="min-w-0 flex-1">{label}</span>
        </ToolToggle>
      ))}
    </div>
  );
  return (
    <div className="space-y-2">
      {ready.length > 0 && grid(ready)}
      {rest.length > 0 &&
        (ready.length === 0 ? (
          <p className="rf-hint">{t("These need a download first. Choose one to see which.")}</p>
        ) : (
          <button
            type="button"
            aria-expanded={more}
            onClick={() => setOpened(!more)}
            className="flex min-h-8 cursor-pointer items-center gap-1.5 text-xs text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
          >
            <ChevronRight
              className={`h-3.5 w-3.5 shrink-0 transition-transform ${more ? "rotate-90" : ""}`}
            />
            {t("More tools, with a download")} ({rest.length})
          </button>
        ))}
      {more && rest.length > 0 && grid(rest)}
    </div>
  );
}
