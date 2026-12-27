import { Download } from "lucide-react";
import { useEffect, useState } from "react";
import { apiFetch } from "@/api/client";
import type { ChoiceOption, ModelConfigPayload } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { formatSize } from "@/lib/formatSize";
import { useAppStore } from "@/stores/useAppStore";

type Small = NonNullable<NonNullable<ModelConfigPayload["first_use"]>["small"]>;

/** A model that is not here yet and too large for the card: downloads its smaller files, and
 * chooses them once they are there. */
export function SmallerVersion({
  small,
  models,
  onSelect,
}: {
  small: Small;
  models: ChoiceOption[];
  onSelect: (checkpoint: string) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const setDownloadsOpen = useAppStore((s) => s.setDownloadsOpen);
  const [asked, setAsked] = useState(false);
  const [starting, setStarting] = useState(false);
  const here = models.find((model) => model.value.split(/[\\/]/).pop() === small.model)?.value;
  useEffect(() => {
    if (asked && here) onSelect(here);
  }, [asked, here, onSelect]);

  const get = async () => {
    setAsked(true);
    if (here) return;
    setStarting(true);
    try {
      await apiFetch("/api/v1/models/starters/download", {
        method: "POST",
        body: JSON.stringify({ purpose: small.purpose, small: true }),
      });
      setDownloadsOpen(true);
    } catch (err) {
      setAsked(false);
      pushToast("error", err instanceof Error ? err.message : t("Download failed to start."));
    } finally {
      setStarting(false); // A stopped download can be started again.
    }
  };

  return (
    <div className="space-y-1.5">
      <p className="rf-hint">
        {t("A smaller version suits your graphics card better.")}{" "}
        {small.vram_bytes != null &&
          t("Needs about {size} of GPU memory.", { size: formatSize(small.vram_bytes) })}
      </p>
      <button
        type="button"
        disabled={starting}
        onClick={() => void get()}
        className="rf-btn-secondary flex min-h-9 w-full cursor-pointer items-center justify-center gap-1.5 px-3 text-xs"
      >
        <Download className="h-3.5 w-3.5" />
        {here
          ? t("Use the smaller version")
          : t("Download {size}", { size: formatSize(small.missing_bytes) })}
      </button>
    </div>
  );
}
