import { ImageUp, X } from "lucide-react";
import { mediaUrl, uploadMedia } from "@/api/client";
import type { MediaRef } from "@/components/create/controlOptionsState";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

const MAX_LAYERS = 16;

/** Qwen Layered: the image to split and how many transparent layers to return. */
export function LayeredPanel({
  layers,
  onLayers,
  source,
  onSource,
}: {
  layers: number;
  onLayers: (layers: number) => void;
  source: MediaRef | null;
  onSource: (source: MediaRef | null) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);

  const upload = async (file: File | undefined) => {
    if (!file) return;
    try {
      const res = await uploadMedia(file);
      onSource({ path: res.path, url: res.url });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Upload failed"));
    }
  };

  return (
    <div className="space-y-2">
      <div className="rf-heading">{t("Qwen Layered")}</div>
      <p className="rf-hint">
        {t("Splits a picture into see-through layers. Number of images sets how many times.")}
      </p>
      <label className="text-xs text-[var(--rf-text-muted)] block">
        {t("Number of layers")} ({layers})
        <input
          type="range"
          min={1}
          max={MAX_LAYERS}
          value={layers}
          onChange={(e) => onLayers(Number(e.target.value))}
          className="w-full"
        />
      </label>
      {source ? (
        <div className="flex items-center gap-2">
          <img
            src={mediaUrl(source.url)}
            alt={t("Image to split into layers")}
            className="w-12 h-12 rounded object-cover border border-[var(--rf-border)]"
          />
          <span className="flex-1 text-xs text-[var(--rf-text-muted)]">
            {t("Image to split into layers")}
          </span>
          <button
            onClick={() => onSource(null)}
            title={t("Clear")}
            aria-label={t("Clear")}
            className="rf-btn-ghost grid h-8 w-8 shrink-0 cursor-pointer place-items-center"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      ) : (
        <label className="relative focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--rf-accent)] rf-btn-secondary w-full min-h-8 py-1 text-[0.8125rem] flex items-center justify-center gap-1.5 cursor-pointer">
          <ImageUp className="w-3.5 h-3.5" />
          {t("Image to split into layers")}
          <input
            type="file"
            accept="image/*"
            className="sr-only"
            onChange={(e) => {
              void upload(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </label>
      )}
      <p className="rf-hint">
        {t("Describe the whole picture. Leave Upscale off and save as PNG or EXR.")}
      </p>
    </div>
  );
}
