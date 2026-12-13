import { ImageUp, X } from "lucide-react";
import { mediaUrl, uploadMedia } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

const MAX_LAYERS = 16;

export interface LayerSource {
  path: string;
  url: string;
}

/** Qwen Layered: the image to split and how many transparent layers to return. */
export function LayeredPanel({
  layers,
  onLayers,
  source,
  onSource,
}: {
  layers: number;
  onLayers: (layers: number) => void;
  source: LayerSource | null;
  onSource: (source: LayerSource | null) => void;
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
      <div className="text-xs font-semibold text-[var(--rf-text-muted)]">{t("Qwen Layered")}</div>
      <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
        {t("Splits this image into ordered transparent layers. Image count controls repetitions.")}
      </p>
      <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block">
        {t("Output layers")} ({layers})
        <input
          type="range"
          min={1}
          max={MAX_LAYERS}
          value={layers}
          onChange={(e) => onLayers(Number(e.target.value))}
          className="w-full accent-[var(--rf-accent)]"
        />
      </label>
      {source ? (
        <div className="flex items-center gap-2">
          <img
            src={mediaUrl(source.url)}
            alt={t("Image to split into layers")}
            className="w-12 h-12 rounded object-cover border border-[var(--rf-border)]"
          />
          <span className="flex-1 text-[0.6875rem] text-[var(--rf-text-muted)]">
            {t("Image to split into layers")}
          </span>
          <button
            onClick={() => onSource(null)}
            title={t("Clear")}
            className="p-1 rounded rf-btn-secondary cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      ) : (
        <label className="rf-btn-secondary w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer">
          <ImageUp className="w-3.5 h-3.5" />
          {t("Image to split into layers")}
          <input
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              void upload(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </label>
      )}
      <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
        {t("Describe the overall scene. Keep automatic upscaling off and use PNG or EXR.")}
      </p>
    </div>
  );
}
