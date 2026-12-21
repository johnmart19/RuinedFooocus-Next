import {
  Box,
  Clapperboard,
  Image,
  Layers,
  Maximize2,
  MessageSquare,
  Music2,
  Network,
  Puzzle,
  Sparkles,
  Spline,
  Tag,
  Type,
} from "lucide-react";

const ICONS = {
  images: Image,
  video: Clapperboard,
  "3d": Box,
  audio: Music2,
  chat: MessageSquare,
} as const;

// Parts (VAEs, text encoders, upscalers...) are published without pictures, so
// their card shows what the file is instead of an empty "missing image".
const KIND_ICONS = {
  vae: Layers,
  text_encoders: Type,
  upscalers: Maximize2,
  embeddings: Tag,
  loras: Sparkles,
  hypernetworks: Network,
  model_patches: Puzzle,
  controlnets: Spline,
  clip_vision: Image,
} as const;

/** The one picture a model card shows when it has none: its kind's or medium's icon. */
export function ModelPlaceholder({
  media,
  kind,
  className = "",
}: {
  media: string;
  kind?: string;
  className?: string;
}) {
  const Icon =
    KIND_ICONS[kind as keyof typeof KIND_ICONS] ?? ICONS[media as keyof typeof ICONS] ?? Image;
  return (
    <>
      {kind && kind in KIND_ICONS && (
        <span
          aria-hidden="true"
          className="absolute inset-0 bg-gradient-to-br from-[var(--rf-accent)]/10 to-transparent"
        />
      )}
      <Icon
        aria-hidden="true"
        className={`absolute inset-0 m-auto w-8 h-8 text-[var(--rf-text-dim)] opacity-60 ${className}`}
      />
    </>
  );
}
