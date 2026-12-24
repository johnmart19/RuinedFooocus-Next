import {
  AudioLines,
  AudioWaveform,
  Camera,
  Captions,
  Clapperboard,
  Eraser,
  Expand,
  FileMusic,
  Grid3x3,
  Info,
  Maximize2,
  MessageCircle,
  Minimize2,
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
import { ReadyTools } from "@/components/editor/ReadyTools";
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
  speech: AudioWaveform,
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
  "mesh:decimate": Minimize2,
  "mesh:unwrap": Grid3x3,
  "mesh:render": Camera,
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
    <ReadyTools
      tools={goals.map(({ id, label, missing }) => ({
        id,
        label: t(label),
        icon: ICONS[id] ?? Wrench,
        missing,
      }))}
      chosen={chosen}
      onPick={onPick}
    />
  );
}
