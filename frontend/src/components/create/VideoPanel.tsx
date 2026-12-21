import type { MediaSettings } from "@/api/types";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { useI18n } from "@/i18n/useI18n";
import { inputFieldHint } from "@/lib/workspaceCapabilities";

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
  requiresImage = false,
  requiresVideo = false,
  requiresAudio = false,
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
  requiresImage?: boolean;
  requiresVideo?: boolean;
  requiresAudio?: boolean;
}) {
  const { t } = useI18n();
  const heading = media.kind === "audio" ? t("Audio") : media.kind === "3d" ? t("3D") : t("Video");
  const hintFor = (kind: string) => {
    const hint = inputFieldHint(media, kind);
    return hint ? t(hint) : null;
  };
  const seconds = frameRate > 0 ? length / frameRate : 0;

  return (
    <div
      className="rf-panel rounded-xl p-3 space-y-3"
      data-section="media-panel"
      data-rf-field="media"
    >
      <div className="text-xs font-semibold text-[var(--rf-text-muted)]">{heading}</div>

      {media.kind === "audio" && media.duration && onAudioDuration && (
        <SliderNumberField
          label={t("Duration")}
          unit="s"
          value={audioDuration || media.duration.default}
          min={media.duration.min ?? 1}
          max={media.duration.max ?? 600}
          step={media.duration.step ?? 1}
          defaultValue={media.duration.default}
          onChange={onAudioDuration}
        />
      )}

      {media.kind === "video" && media.length && (
        <SliderNumberField
          label={t("Length")}
          unit={t("frames")}
          value={length || media.length.default}
          min={media.length.min ?? 1}
          max={media.length.max ?? 2000}
          // Twice the length the model is made for: beyond it clips fall apart.
          sliderMax={
            (media.length.min ?? 1) +
            Math.round((2 * media.length.default) / (media.length.step || 1)) *
              (media.length.step || 1)
          }
          step={media.length.step ?? 1}
          defaultValue={media.length.default}
          onChange={onLength}
        />
      )}

      {media.kind === "video" && media.frame_rate && (
        <SliderNumberField
          label={t("Frame rate")}
          unit="fps"
          value={frameRate || media.frame_rate.default}
          min={media.frame_rate.min ?? 1}
          max={media.frame_rate.max ?? 240}
          sliderMax={60}
          step={media.frame_rate.step ?? 1}
          defaultValue={media.frame_rate.default}
          onChange={onFrameRate}
        />
      )}

      {media.kind === "video" && seconds > 0 && (
        <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
          {t("{frames} frames at {fps} fps: about {seconds} s of video.", {
            frames: length || media.length?.default || 0,
            fps: frameRate || media.frame_rate?.default || 0,
            seconds: seconds.toFixed(1),
          })}
        </p>
      )}

      {media.from_image && (
        <MediaDropZone
          kind="image"
          label={media.kind === "3d" || requiresImage ? t("Input image") : t("Start image")}
          accept="image/*"
          field="startImage"
          pickFromGallery
          hint={hintFor("image")}
          value={startImage}
          required={requiresImage}
          onChange={onStartImage}
        />
      )}

      {media.from_video && onInputVideo && (
        <MediaDropZone
          kind="video"
          label={t("Input video")}
          accept="video/*"
          field="inputVideo"
          pickFromGallery
          hint={hintFor("video")}
          value={inputVideo}
          required={requiresVideo}
          onChange={onInputVideo}
        />
      )}

      {media.from_audio && onInputAudio && (
        <MediaDropZone
          kind="audio"
          label={t("Input audio")}
          accept="audio/*"
          field="inputAudio"
          pickFromGallery
          hint={hintFor("audio")}
          value={inputAudio}
          required={requiresAudio}
          onChange={onInputAudio}
        />
      )}
    </div>
  );
}
