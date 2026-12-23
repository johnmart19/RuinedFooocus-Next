import type { MediaSettings } from "@/api/types";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { useI18n } from "@/i18n/useI18n";

/** How long a clip or a sound is, and a clip's frame rate. */
export function VideoPanel({
  media,
  length,
  onLength,
  frameRate,
  onFrameRate,
  audioDuration = 0,
  onAudioDuration,
}: {
  media: MediaSettings;
  length: number;
  onLength: (frames: number) => void;
  frameRate: number;
  onFrameRate: (fps: number) => void;
  audioDuration?: number;
  onAudioDuration?: (seconds: number) => void;
}) {
  const { t } = useI18n();
  const isVideo = media.kind === "video";
  const seconds = frameRate > 0 ? length / frameRate : 0;
  const hasDuration = media.kind === "audio" && media.duration && onAudioDuration;
  if (!hasDuration && !(isVideo && (media.length || media.frame_rate))) return null;

  return (
    <div
      className="space-y-3"
      data-section="media-panel"
      data-rf-field="videoLength videoFrameRate audioDuration"
    >
      {hasDuration && media.duration && (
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

      {isVideo && media.length && (
        <div className="space-y-1">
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
          {seconds > 0 && (
            <p className="rf-hint">
              {t("{frames} frames at {fps} fps: about {seconds} s of video.", {
                frames: length || media.length.default,
                fps: frameRate || media.frame_rate?.default || 0,
                seconds: seconds.toFixed(1),
              })}
            </p>
          )}
        </div>
      )}

      {isVideo && media.frame_rate && (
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
    </div>
  );
}
