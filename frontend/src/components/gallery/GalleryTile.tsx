import { useState, type ReactNode } from "react";
import { Box, Check, FileMusic, Music, Play } from "lucide-react";
import { mediaUrl } from "@/api/client";
import type { GalleryItem } from "@/api/types";
import { modelLabel } from "@/lib/modelLabels";
import { itemTitle, madeText, madeTime, toolName } from "@/components/gallery/itemText";
import { MediaImage } from "@/components/media/MediaImage";
import { useI18n } from "@/i18n/useI18n";
import { model3dPoster } from "@/lib/model3dPoster";
import { prepareModel } from "@/lib/modelFile";
import { useAppStore } from "@/stores/useAppStore";

const seconds = (value: number) => `${value.toFixed(1)} s`;

/** A result in the grid: its picture, what was asked for, and what made it. */
export function GalleryTile({
  item,
  selected,
  picked,
  onSelect,
  onOpen,
}: {
  item: GalleryItem;
  selected: boolean;
  /** While several files are being selected: whether this one is. */
  picked?: boolean;
  onSelect: (range: boolean) => void;
  onOpen: () => void;
}) {
  const { t } = useI18n();
  const picking = picked !== undefined;
  const locale = useAppStore((s) => s.locale);
  const title = itemTitle(item, t, locale);
  const tool = toolName(item.model);
  // The line below says what the title does not: the tool or model, and the time.
  const listed = useAppStore((s) => s.bootstrap?.checkpoints);
  const maker = tool ? t(tool) : modelLabel(item.model, listed);
  const size = item.width && item.height ? `${item.width} × ${item.height}` : "";
  const time = title === madeText(item, locale) ? "" : madeTime(item, locale);
  return (
    <button
      type="button"
      onClick={(event) => onSelect(event.shiftKey)}
      onDoubleClick={picking ? undefined : onOpen}
      title={item.prompt || item.filename}
      aria-label={`${title}, ${item.filename}`}
      role={picking ? "checkbox" : undefined}
      aria-checked={picked}
      aria-pressed={picking ? undefined : selected}
      data-selected={picking ? picked : selected}
      className="rf-card flex cursor-pointer flex-col text-left"
    >
      <span className="relative flex aspect-square w-full items-center justify-center overflow-hidden bg-[var(--rf-bg-input)]">
        <TilePicture item={item} />
        {picking && (
          <span
            aria-hidden
            className={`absolute top-1.5 right-1.5 grid h-6 w-6 place-items-center rounded-full border-2 ${
              picked
                ? "border-[var(--rf-accent)] bg-[var(--rf-accent-fill)] text-[var(--rf-on-accent)]"
                : "border-white bg-black/50"
            }`}
          >
            {picked && <Check className="h-4 w-4" strokeWidth={3} />}
          </span>
        )}
        {item.kind === "video" ? (
          <TileBadge icon={<Play className="h-3 w-3" />}>
            {item.duration ? seconds(item.duration) : t("Video")}
          </TileBadge>
        ) : item.kind === "audio" ? (
          <TileBadge>{item.duration ? seconds(item.duration) : t("Audio")}</TileBadge>
        ) : item.kind === "midi" ? (
          <TileBadge>{item.duration ? `MIDI · ${seconds(item.duration)}` : "MIDI"}</TileBadge>
        ) : item.kind === "3d" ? (
          <TileBadge icon={<Box className="h-3 w-3" />}>
            {(item.filename.split(".").pop() || "3D").toUpperCase()}
          </TileBadge>
        ) : null}
      </span>
      <span className="block w-full min-w-0 space-y-0.5 p-2.5">
        <span className="line-clamp-2 min-h-[2.5em] text-xs leading-tight font-medium [overflow-wrap:anywhere]">
          {title}
        </span>
        <span className="rf-hint flex justify-between gap-2">
          <span className="truncate">{maker && maker !== title ? maker : size}</span>
          <span className="shrink-0 tabular-nums">{time}</span>
        </span>
      </span>
    </button>
  );
}

/** What a result looks like in the grid and in the strip below the large view. */
export function TilePicture({ item, compact = false }: { item: GalleryItem; compact?: boolean }) {
  if (item.kind === "audio" || item.kind === "midi") {
    const Icon = item.kind === "audio" ? Music : FileMusic;
    return (
      <Icon
        aria-hidden
        className={`${compact ? "h-6 w-6" : "h-9 w-9"} text-[var(--rf-text-muted)]`}
      />
    );
  }
  if (item.kind === "3d") return <Model3DPicture item={item} />;
  return (
    <MediaImage
      src={mediaUrl(item.thumbnail_url || item.image_url)}
      // A video's file is no picture to fall back on.
      fallback={item.kind === "video" ? undefined : mediaUrl(item.image_url)}
      alt=""
      lazy
      compact={compact}
      kind={item.kind === "video" ? "video" : "image"}
      className="h-full w-full object-cover"
    />
  );
}

/** A 3D result's picture, drawn once when there is none yet. Once the card shows, a large
 * model gets the light copy that its viewer opens. */
function Model3DPicture({ item }: { item: GalleryItem }) {
  const [poster, setPoster] = useState<string | null>(null);
  const [state, setState] = useState<"saved" | "making" | "none">("saved");
  // Also a kept poster: the backend's address and token change when it restarts.
  const picture = poster ?? (state === "saved" ? item.thumbnail_url : null);
  const src = picture && mediaUrl(picture);
  if (!src)
    return (
      <Box
        aria-hidden
        className={`h-9 w-9 text-[var(--rf-text-muted)] ${state === "making" ? "animate-pulse" : ""}`}
      />
    );
  return (
    <img
      src={src}
      alt=""
      loading="lazy"
      onLoad={() => prepareModel(item.path, item.image_url)}
      onError={() => {
        if (poster) return;
        setState("making");
        void model3dPoster(item.path, item.image_url, item.filename).then((image) => {
          setPoster(image);
          setState("none");
        });
      }}
      className="h-full w-full object-cover"
    />
  );
}

function TileBadge({ icon, children }: { icon?: ReactNode; children: ReactNode }) {
  return (
    <span className="absolute bottom-1.5 left-1.5 flex items-center gap-1 rounded-md bg-black/70 px-1.5 py-0.5 text-xs text-white">
      {icon}
      {children}
    </span>
  );
}
