import { Film, ImageUp, Music, X } from "lucide-react";
import { mediaUrl, uploadMedia } from "@/api/client";
import type { MediaSettings } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

export interface StartImage {
  path: string;
  url: string;
  filename?: string;
}

/** A video, audio or 3D model's own settings (frames/fps, duration, and input media). */
export function VideoPanel({
  media,
  length,
  onLength,
  frameRate,
  onFrameRate,
  audioDuration = 0,
  onAudioDuration,
  startImage,
  onStartImage,
  inputVideo = null,
  onInputVideo,
  inputAudio = null,
  onInputAudio,
}: {
  media: MediaSettings;
  length: number;
  onLength: (frames: number) => void;
  frameRate: number;
  onFrameRate: (fps: number) => void;
  audioDuration?: number;
  onAudioDuration?: (seconds: number) => void;
  startImage: StartImage | null;
  onStartImage: (image: StartImage | null) => void;
  inputVideo?: StartImage | null;
  onInputVideo?: (video: StartImage | null) => void;
  inputAudio?: StartImage | null;
  onInputAudio?: (audio: StartImage | null) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);

  const upload = async (
    file: File | undefined,
    setter: ((item: StartImage | null) => void) | undefined,
  ) => {
    if (!file || !setter) return;
    try {
      const res = await uploadMedia(file);
      setter({ path: res.path, url: res.url, filename: res.filename || file.name });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Upload failed"));
    }
  };

  const heading = media.kind === "audio" ? t("Audio") : media.kind === "3d" ? t("3D") : t("Video");
  const seconds = frameRate > 0 ? length / frameRate : 0;
  return (
    <div className="rf-panel rounded-xl p-3 space-y-2.5" data-section="media-panel">
      <div className="text-xs font-semibold text-[var(--rf-text-muted)]">{heading}</div>
      {media.kind === "audio" && media.duration && onAudioDuration && (
        <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block">
          {t("Duration (seconds)")}
          <input
            type="number"
            min={media.duration.min ?? 1}
            max={media.duration.max ?? 600}
            step={media.duration.step ?? 1}
            value={audioDuration}
            onChange={(e) => onAudioDuration(Number(e.target.value))}
            className="rf-input w-full px-2.5 py-1.5 text-xs mt-1"
          />
        </label>
      )}
      {media.kind === "video" && (media.length || media.frame_rate) && (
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
      )}
      {media.kind === "video" && seconds > 0 && (
        <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
          {t("About {seconds} s of video.", { seconds: seconds.toFixed(1) })}
        </p>
      )}
      {media.from_image &&
        (startImage ? (
          <div className="flex items-center gap-2">
            <img
              src={mediaUrl(startImage.url)}
              alt={media.kind === "3d" ? t("Input image") : t("Start image")}
              className="w-12 h-12 rounded object-cover border border-[var(--rf-border)]"
            />
            <span className="flex-1 text-[0.6875rem] text-[var(--rf-text-muted)]">
              {media.kind === "3d" ? t("Input image") : t("Start image")}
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
            {media.from_prompt
              ? t("Start from an image (optional)")
              : media.kind === "3d"
                ? t("Input image")
                : t("Start image")}
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                void upload(e.target.files?.[0], onStartImage);
                e.target.value = "";
              }}
            />
          </label>
        ))}
      {media.from_video &&
        onInputVideo &&
        (inputVideo ? (
          <div className="flex items-center gap-2">
            <Film className="w-4 h-4 text-[var(--rf-accent)] shrink-0" />
            <span className="flex-1 text-[0.6875rem] text-[var(--rf-text-muted)] truncate">
              {inputVideo.filename || t("Input video")}
            </span>
            <button
              onClick={() => onInputVideo(null)}
              title={t("Clear")}
              className="p-1 rounded rf-btn-secondary cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        ) : (
          <label className="rf-btn-secondary w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer">
            <Film className="w-3.5 h-3.5" />
            {t("Input video")}
            <input
              type="file"
              accept="video/*"
              className="hidden"
              onChange={(e) => {
                void upload(e.target.files?.[0], onInputVideo);
                e.target.value = "";
              }}
            />
          </label>
        ))}
      {media.from_audio &&
        onInputAudio &&
        (inputAudio ? (
          <div className="flex items-center gap-2">
            <Music className="w-4 h-4 text-[var(--rf-accent)] shrink-0" />
            <span className="flex-1 text-[0.6875rem] text-[var(--rf-text-muted)] truncate">
              {inputAudio.filename || t("Input audio")}
            </span>
            <button
              onClick={() => onInputAudio(null)}
              title={t("Clear")}
              className="p-1 rounded rf-btn-secondary cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        ) : (
          <label className="rf-btn-secondary w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer">
            <Music className="w-3.5 h-3.5" />
            {t("Input audio")}
            <input
              type="file"
              accept="audio/*"
              className="hidden"
              onChange={(e) => {
                void upload(e.target.files?.[0], onInputAudio);
                e.target.value = "";
              }}
            />
          </label>
        ))}
    </div>
  );
}
