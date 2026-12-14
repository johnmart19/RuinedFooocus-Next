import { ImageUp, X } from "lucide-react";
import { mediaUrl, uploadMedia } from "@/api/client";
import type { MediaSettings } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

export interface StartImage {
  path: string;
  url: string;
}

/** A video model's own settings: length, frame rate and the image the clip starts from. */
export function VideoPanel({
  media,
  length,
  onLength,
  frameRate,
  onFrameRate,
  startImage,
  onStartImage,
}: {
  media: MediaSettings;
  length: number;
  onLength: (frames: number) => void;
  frameRate: number;
  onFrameRate: (fps: number) => void;
  startImage: StartImage | null;
  onStartImage: (image: StartImage | null) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);

  const upload = async (file: File | undefined) => {
    if (!file) return;
    try {
      const res = await uploadMedia(file);
      onStartImage({ path: res.path, url: res.url });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Upload failed"));
    }
  };

  const seconds = frameRate > 0 ? length / frameRate : 0;
  return (
    <div className="rf-panel rounded-xl p-3 space-y-2.5">
      <div className="text-xs font-semibold text-[var(--rf-text-muted)]">{t("Video")}</div>
      <div className="grid grid-cols-2 gap-2">
        {media.length && (
          <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block">
            {t("Length (frames)")}
            <input
              type="number"
              min={media.length.min ?? 1}
              max={media.length.max ?? 2000}
              step={media.length.step ?? 1}
              value={length}
              onChange={(e) => onLength(Number(e.target.value))}
              className="rf-input w-full px-2.5 py-1.5 text-xs mt-1"
            />
          </label>
        )}
        {media.frame_rate && (
          <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block">
            {t("Frame rate")}
            <input
              type="number"
              min={media.frame_rate.min ?? 1}
              max={media.frame_rate.max ?? 240}
              step={1}
              value={frameRate}
              onChange={(e) => onFrameRate(Number(e.target.value))}
              className="rf-input w-full px-2.5 py-1.5 text-xs mt-1"
            />
          </label>
        )}
      </div>
      {seconds > 0 && (
        <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
          {t("About {seconds} s of video.", { seconds: seconds.toFixed(1) })}
        </p>
      )}
      {media.from_image &&
        (startImage ? (
          <div className="flex items-center gap-2">
            <img
              src={mediaUrl(startImage.url)}
              alt={t("Start image")}
              className="w-12 h-12 rounded object-cover border border-[var(--rf-border)]"
            />
            <span className="flex-1 text-[0.6875rem] text-[var(--rf-text-muted)]">
              {t("Start image")}
            </span>
            <button
              onClick={() => onStartImage(null)}
              title={t("Clear")}
              className="p-1 rounded rf-btn-secondary cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        ) : (
          <label className="rf-btn-secondary w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer">
            <ImageUp className="w-3.5 h-3.5" />
            {media.from_prompt ? t("Start from an image (optional)") : t("Start image")}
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
        ))}
    </div>
  );
}
