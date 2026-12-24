import {
  AudioLines,
  Captions,
  Clapperboard,
  Download,
  Eraser,
  Expand,
  FileMusic,
  Info,
  Maximize2,
  MessageCircle,
  Mic,
  Move,
  Music,
  PersonStanding,
  Palette,
  RefreshCw,
  Scan,
  Share2,
  Timer,
  UserRound,
  Users,
  Wand2,
  Waves,
  Wrench,
} from "lucide-react";
import { ToolToggle } from "@/components/editor/ToolField";
import { useI18n } from "@/i18n/useI18n";
import type { MediaGoal } from "@/lib/mediaGoals";

const ICONS: Record<string, typeof Wrench> = {
  listen: Captions,
  who: Users,
  clean: AudioLines,
  voice: Mic,
  song: Music,
  midi: FileMusic,
  talk: MessageCircle,
  dance: PersonStanding,
  timing: Timer,
  sharper: Maximize2,
  smooth: Waves,
  change: Wand2,
  remove: Eraser,
  extend: Expand,
  person: UserRound,
  motion: Move,
  restage: Clapperboard,
  maps: Scan,
  texture: Wand2,
  "mesh:face": RefreshCw,
  "mesh:paint": Palette,
  "mesh:rig": PersonStanding,
  "sculta:inspect": Info,
  "sculta:export": Share2,
};

/** "What do you want to do?": the goals; the models that do the chosen one come after. */
export function MediaGoals({
  goals,
  chosen,
  onPick,
}: {
  goals: MediaGoal[];
  chosen: string;
  onPick: (id: string) => void;
}) {
  const { t } = useI18n();
  return (
    <div className="grid grid-cols-2 gap-1.5">
      {goals.map((goal) => {
        const Icon = ICONS[goal.id] ?? Wrench;
        return (
          <ToolToggle
            key={goal.id}
            pressed={goal.id === chosen}
            title={goal.missing ? t("Needs a model") : undefined}
            onClick={() => onPick(goal.id)}
            className="flex min-h-10 items-center gap-2 text-left"
          >
            <Icon className="h-4 w-4 shrink-0" />
            <span className="min-w-0 flex-1">{t(goal.label)}</span>
            {goal.missing && (
              <Download
                aria-label={t("Needs a model")}
                className="h-3.5 w-3.5 shrink-0 text-[var(--rf-text-dim)]"
              />
            )}
          </ToolToggle>
        );
      })}
    </div>
  );
}
