import { useState } from "react";
import { ImageOff, VideoOff, VolumeX } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";

const ICONS = { image: ImageOff, video: VideoOff, audio: VolumeX } as const;

/** Shown in place of a file that cannot be loaded: an icon and what may have happened. */
export function MediaMissing({
  kind = "image",
  compact = false,
  className = "",
}: {
  kind?: keyof typeof ICONS;
  /** Icon only, for small thumbnails. */
  compact?: boolean;
  className?: string;
}) {
  const { t } = useI18n();
  const Icon = ICONS[kind];
  const label = t("This file cannot be opened");
  if (compact)
    return (
      <span role="img" aria-label={label} title={label} className="grid place-items-center">
        <Icon aria-hidden className="h-5 w-5 text-[var(--rf-text-dim)]" />
      </span>
    );
  return (
    <div
      className={`flex flex-col items-center justify-center gap-1.5 p-3 text-center ${className}`}
    >
      <Icon aria-hidden className="h-6 w-6 text-[var(--rf-text-dim)]" />
      <span className="text-xs font-medium text-[var(--rf-text-muted)]">{label}</span>
      <span className="rf-hint">{t("It may have been moved or deleted.")}</span>
    </div>
  );
}

/** A picture that tries its fallback address, then shows an icon instead of the
 * browser's broken picture. */
export function MediaImage({
  src,
  fallback,
  alt,
  className = "",
  missingClassName = "",
  kind = "image",
  compact = false,
  lazy = false,
}: {
  src: string;
  fallback?: string;
  alt: string;
  className?: string;
  missingClassName?: string;
  kind?: "image" | "video";
  compact?: boolean;
  lazy?: boolean;
}) {
  // How many addresses failed, for this picture only.
  const [failed, setFailed] = useState<{ src: string; count: number }>({ src, count: 0 });
  const count = failed.src === src ? failed.count : 0;
  const addresses = [src, fallback].filter(
    (address, index, all): address is string => Boolean(address) && all.indexOf(address) === index,
  );
  if (count >= addresses.length)
    return <MediaMissing kind={kind} compact={compact} className={missingClassName} />;
  return (
    <img
      key={addresses[count]}
      src={addresses[count]}
      alt={alt}
      loading={lazy ? "lazy" : undefined}
      onError={() => setFailed({ src, count: count + 1 })}
      className={className}
    />
  );
}
