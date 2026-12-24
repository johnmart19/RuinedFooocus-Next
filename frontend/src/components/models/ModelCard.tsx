import type { ReactNode } from "react";
import { mediaUrl } from "@/api/client";
import { ModelPlaceholder } from "@/components/models/ModelPlaceholder";
import { Badge } from "@/components/ui/Badge";
import { useI18n } from "@/i18n/useI18n";

/** The grid all model cards stand in: as many columns as fit beside an open panel. */
export const MODEL_GRID =
  "grid grid-cols-[repeat(auto-fill,minmax(min(100%,13rem),1fr))] gap-3 items-stretch";

/** A model on the Models page, installed or to download: what it is, what it is good
 * for, its size, and its own button. The name opens the details and covers the card. */
export function ModelCard({
  media,
  kind,
  picture = true,
  preview,
  mature = false,
  overlay,
  label,
  title,
  description,
  facts,
  badges,
  selected,
  onOpen,
  children,
}: {
  media: string;
  kind?: string;
  /** False for models published without pictures: no empty frame. */
  picture?: boolean;
  preview?: string | null;
  /** The preview is rated mature: blurred until the setting is on. */
  mature?: boolean;
  /** On the picture, above the card's own click. */
  overlay?: ReactNode;
  /** Its family or type. */
  label?: ReactNode;
  title: string;
  description?: string;
  /** Size, memory, version: one quiet line. */
  facts?: ReactNode;
  badges?: ReactNode;
  selected?: boolean;
  onOpen?: () => void;
  children?: ReactNode;
}) {
  return (
    <article data-selected={selected} className="rf-card relative flex h-full flex-col">
      {picture && (
        <div className="relative aspect-[4/3] w-full shrink-0 overflow-hidden bg-[var(--rf-bg-input)]">
          <ModelPlaceholder media={media} kind={kind} />
          {preview && (
            <img
              key={preview}
              src={mediaUrl(preview)}
              alt=""
              loading="lazy"
              onError={(event) => {
                event.currentTarget.hidden = true;
              }}
              className={`relative h-full w-full object-cover ${mature ? "rf-mature" : ""}`}
            />
          )}
          {label && (
            <span
              title={typeof label === "string" ? label : undefined}
              className="absolute top-2 left-2 max-w-[calc(100%-1rem)] truncate rounded-md bg-black/70 px-1.5 py-0.5 text-xs text-white"
            >
              {label}
            </span>
          )}
          {overlay && <div className="absolute inset-x-2 bottom-2 z-10 flex">{overlay}</div>}
        </div>
      )}
      <div className="flex w-full min-w-0 flex-1 flex-col gap-1.5 p-3">
        {!picture && label && (
          <span title={typeof label === "string" ? label : undefined} className="rf-hint truncate">
            {label}
          </span>
        )}
        <h3 title={title} className="text-sm leading-snug font-medium [overflow-wrap:anywhere]">
          {onOpen ? (
            <button
              type="button"
              onClick={onOpen}
              aria-pressed={Boolean(selected)}
              className="block cursor-pointer text-left after:absolute after:inset-0 after:rounded-[var(--rf-radius)] focus-visible:outline-none focus-visible:after:outline-2 focus-visible:after:-outline-offset-2 focus-visible:after:outline-[var(--rf-accent)]"
            >
              <span className="line-clamp-2">{title}</span>
            </button>
          ) : (
            <span className="line-clamp-2">{title}</span>
          )}
        </h3>
        {description && <p className="rf-hint line-clamp-2">{description}</p>}
        <div className="mt-auto space-y-2 pt-0.5">
          {facts && <div className="rf-hint tabular-nums">{facts}</div>}
          {badges && <div className="flex flex-wrap gap-1 empty:hidden">{badges}</div>}
          {children && <div className="relative z-10 space-y-2">{children}</div>}
        </div>
      </div>
    </article>
  );
}

/** Whether a model fits this PC's GPU; nothing when the GPU or the model's need is unknown. */
export function FitBadge({ fits }: { fits: boolean | null }) {
  const { t } = useI18n();
  if (fits === null) return null;
  return fits ? (
    <Badge tone="success">{t("Fits on the GPU")}</Badge>
  ) : (
    <Badge tone="warning">{t("Uses system RAM, slower")}</Badge>
  );
}
