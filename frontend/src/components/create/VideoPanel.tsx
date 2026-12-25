import type { MediaSettings } from "@/api/types";
import { SliderNumberField } from "@/components/ui/SliderNumberField";
import { useI18n } from "@/i18n/useI18n";
import { framesFor, secondsOf } from "@/lib/clipLength";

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
  const range = media.length;
  const fps = frameRate || media.frame_rate?.default || 0;
  const frames = length || range?.default || 0;
  // Twice the length the model is made for: beyond it clips fall apart.
  const longest = range ? 2 * range.default : 0;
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

      {isVideo && range && fps > 0 && (
        <div className="space-y-1">
          <SliderNumberField
            label={t("Length")}
            unit="s"
            value={secondsOf(frames, fps)}
            min={0.1}
            max={secondsOf(range.max ?? 2000, fps)}
            sliderMax={secondsOf(longest, fps)}
            step={0.1}
            defaultValue={secondsOf(range.default, fps)}
            onChange={(seconds) => onLength(framesFor(seconds, fps, range))}
          />
          <p className="rf-hint">{t("{frames} frames at {fps} per second", { frames, fps })}</p>
        </div>
      )}
      {isVideo && range && fps === 0 && (
        <SliderNumberField
          label={t("Length")}
          unit={t("frames")}
          value={frames}
          min={range.min ?? 1}
          max={range.max ?? 2000}
          sliderMax={longest}
          step={range.step ?? 1}
          defaultValue={range.default}
          onChange={onLength}
        />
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
          onChange={(next) => {
            onFrameRate(next);
            // The clip keeps its seconds, not its frames.
            if (range && next > 0) onLength(framesFor(frames / fps, next, range));
          }}
        />
      )}
    </div>
  );
}
