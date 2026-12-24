import { useState } from "react";
import { Check, Download, Play } from "lucide-react";
import { apiFetch } from "@/api/client";
import type { CatalogueModelItem } from "@/api/types";
import { MODEL_GRID, ModelCard } from "@/components/models/ModelCard";
import { RfSelect } from "@/components/RfSelect";
import { Badge } from "@/components/ui/Badge";
import { useI18n } from "@/i18n/useI18n";
import { formatSize } from "@/lib/formatSize";
import { useAppStore } from "@/stores/useAppStore";

/** A vision model's second file; it downloads with the model, so it stands last. */
const isProjector = (group: CatalogueModelItem[]) => /^mmproj/i.test(group[0].name);

const fileName = (path: string) => path.split(/[\\/]/).pop() || path;

const BUTTON =
  "rf-btn-secondary flex min-h-8 w-full cursor-pointer items-center justify-center gap-1.5 text-xs";

/** RF's own list of chat models: one card per model, its quantizations in a menu. */
export function ChatCatalogue({ items }: { items: CatalogueModelItem[] }) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  // The quantization chosen on each card, by model name.
  const [choice, setChoice] = useState<Record<string, string>>({});
  const groups = Object.values(
    items.reduce<Record<string, CatalogueModelItem[]>>((all, entry) => {
      (all[entry.name] ||= []).push(entry);
      return all;
    }, {}),
  ).sort((a, b) => Number(isProjector(a)) - Number(isProjector(b)));
  const pictures = items.some((item) => item.preview_url);

  const download = async (entry: CatalogueModelItem) => {
    try {
      await apiFetch("/api/v1/models/downloads", {
        method: "POST",
        body: JSON.stringify({ key: entry.key }),
      });
      pushToast("info", t("Started download: {name}", { name: entry.filename }));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Download failed to start."));
    }
  };

  return (
    <div className={MODEL_GRID}>
      {groups.map((group) => {
        const name = group[0].name;
        const entry =
          group.find((item) => item.key === choice[name]) ||
          group.find((item) => item.installed) ||
          group.find((item) => /^Q8/i.test(item.quant || "")) ||
          group[0];
        return (
          <ModelCard
            key={name}
            media="chat"
            picture={pictures}
            preview={entry.preview_url}
            title={name}
            label={isProjector(group) ? t("Vision projector") : undefined}
            badges={
              entry.installed && (
                <Badge tone="success">
                  <Check aria-hidden className="h-3 w-3" />
                  {t("Installed")}
                </Badge>
              )
            }
            // With several versions, the menu says it.
            facts={
              group.length > 1
                ? undefined
                : [entry.quant, formatSize(entry.size_bytes)].filter(Boolean).join(" · ")
            }
          >
            {group.length > 1 && (
              <RfSelect
                size="sm"
                ariaLabel={t("Version")}
                value={entry.key}
                onChange={(key) => setChoice((prev) => ({ ...prev, [name]: key }))}
                options={group.map((item) => ({
                  value: item.key,
                  label: [
                    item.quant || item.filename,
                    formatSize(item.size_bytes),
                    item.installed ? `✓ ${t("Installed")}` : "",
                  ]
                    .filter(Boolean)
                    .join(" · "),
                }))}
                className="w-full"
              />
            )}
            {!entry.installed ? (
              <button type="button" onClick={() => void download(entry)} className={BUTTON}>
                <Download className="h-3.5 w-3.5" />
                {t("Download")}
              </button>
            ) : (
              !isProjector(group) && (
                <button
                  type="button"
                  onClick={() => useAppStore.getState().chatWith(fileName(entry.filename))}
                  className={BUTTON}
                >
                  <Play className="h-3.5 w-3.5" />
                  {t("Use this model")}
                </button>
              )
            )}
          </ModelCard>
        );
      })}
    </div>
  );
}
