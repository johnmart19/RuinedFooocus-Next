import { Box, Clapperboard, Image, MessageSquare, Music2 } from "lucide-react";

const ICONS = {
  images: Image,
  video: Clapperboard,
  "3d": Box,
  audio: Music2,
  chat: MessageSquare,
} as const;

/** The one picture a model card shows when it has none: its medium's icon. */
export function ModelPlaceholder({ media, className = "" }: { media: string; className?: string }) {
  const Icon = ICONS[media as keyof typeof ICONS] ?? Image;
  return (
    <Icon
      aria-hidden="true"
      className={`absolute inset-0 m-auto w-8 h-8 text-[var(--rf-text-dim)] opacity-40 ${className}`}
    />
  );
}
