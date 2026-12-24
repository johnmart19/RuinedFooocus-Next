import { mediaUrl } from "@/api/client";
import type { InstalledModelItem } from "@/api/types";
import { MODEL_GRID, ModelCard } from "@/components/models/ModelCard";
import { kindLabel } from "@/lib/modelKinds";
import { ModelPlaceholder } from "@/components/models/ModelPlaceholder";
import { useI18n } from "@/i18n/useI18n";
import { familyLabel } from "@/lib/familyLabel";
import { formatSize } from "@/lib/formatSize";

const COMPACT_GRID = "grid grid-cols-[repeat(auto-fill,minmax(min(100%,19rem),1fr))] gap-2";

/** The models on this PC, as picture cards or as short rows. */
export function InstalledModels({
  models,
  media,
  cards,
  selected,
  onSelect,
}: {
  models: InstalledModelItem[];
  media: string;
  cards: boolean;
  selected: InstalledModelItem | null;
  onSelect: (model: InstalledModelItem) => void;
}) {
  const { t } = useI18n();
  // Chat and audio models have no pictures: their cards then go without a frame.
  const pictures = models.some((item) => item.preview_url) || !["chat", "audio"].includes(media);
  return (
    <div className={cards ? MODEL_GRID : COMPACT_GRID}>
      {models.map((item) => {
        const key = `${item.kind}-${item.name}-${item.path}`;
        const active = selected?.name === item.name && selected?.kind === item.kind;
        const label =
          (familyLabel(item.family) || t(kindLabel(item.kind, media))) +
          (item.edit_only ? ` · ${t("Edit")}` : "");
        const title = item.display_name
          .replace(/\.(gguf|safetensors|ckpt|pt|pth|onnx|bin)$/i, "")
          .replace(/_/g, " ");
        const size = formatSize(item.size_bytes);
        // The type is worth a word when the badge already names the family.
        const type =
          item.family && item.kind !== "checkpoints" ? t(kindLabel(item.kind, media)) : "";
        const facts = [type, size].filter(Boolean).join(" · ");
        if (cards)
          return (
            <ModelCard
              key={key}
              media={media}
              kind={item.kind}
              picture={pictures}
              preview={item.preview_url}
              mature={item.mature_preview}
              label={label}
              title={title}
              facts={facts}
              selected={active}
              onOpen={() => onSelect(item)}
            />
          );
        return (
          <button
            key={key}
            type="button"
            onClick={() => onSelect(item)}
            title={item.display_name}
            aria-pressed={active}
            data-selected={active}
            className="rf-card flex w-full cursor-pointer items-center gap-2.5 p-2 text-left"
          >
            <span className="relative size-11 shrink-0 overflow-hidden rounded-md bg-[var(--rf-bg-input)]">
              <ModelPlaceholder media={media} kind={item.kind} className="h-4! w-4!" />
              {item.preview_url && (
                <img
                  key={item.preview_url}
                  src={mediaUrl(item.preview_url)}
                  alt=""
                  loading="lazy"
                  onError={(event) => {
                    event.currentTarget.hidden = true;
                  }}
                  className={`relative h-full w-full object-cover ${item.mature_preview ? "rf-mature" : ""}`}
                />
              )}
            </span>
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm font-medium">{title}</span>
              <span className="rf-hint block truncate">
                {[label, facts].filter(Boolean).join(" · ")}
              </span>
            </span>
          </button>
        );
      })}
    </div>
  );
}
