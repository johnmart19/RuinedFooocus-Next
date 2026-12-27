import { useEffect, useRef, useState } from "react";
import {
  Download,
  Music,
  Pause,
  Play,
  ZoomIn,
  Repeat,
  RotateCcw,
  RotateCw,
  SkipBack,
} from "lucide-react";
import { PlaybackVolume } from "./PlaybackVolume";
import { playbackGain, subscribeVolume } from "@/lib/playbackVolume";
import type WaveSurfer from "wavesurfer.js";

import { apiFetch, mediaUrl } from "@/api/client";
import { DownloadLink } from "@/components/media/DownloadLink";
import { MediaMissing } from "@/components/media/MediaImage";
import { useI18n } from "@/i18n/useI18n";
import { claimPlayback, releasePlayback } from "@/lib/playbackFocus";
import { SEEK_MEDIA, seekFor } from "@/lib/seekMedia";

const clock = (seconds: number) => {
  const whole = Math.max(0, Math.floor(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
};

/** What RF knows of a sound file: its outline spares loading the whole file to draw it. */
interface Waveform {
  duration: number;
  rate: number;
  channels: number;
  format: string;
  bits: number | null;
  peaks: number[];
}

/** "FLAC 24-bit · 48 kHz · Stereo" */
function describeSound(sound: Waveform, t: (text: string) => string): string {
  const format = sound.format.toUpperCase() + (sound.bits ? ` ${sound.bits}-bit` : "");
  const channels =
    sound.channels === 1 ? t("Mono") : sound.channels === 2 ? t("Stereo") : `${sound.channels} ch`;
  return [format, `${sound.rate / 1000} kHz`, channels].join(" · ");
}

/** The outline of a file RF serves, or null: another address, or one RF cannot read. */
async function waveformOf(url: string, signal: AbortSignal): Promise<Waveform | null> {
  if (!/^(https?:|\/)/.test(url)) return null;
  const path = new URL(url, window.location.href).searchParams.get("path");
  if (!path) return null;
  return apiFetch<Waveform>(`/api/v1/media/waveform?path=${encodeURIComponent(path)}`, {
    signal,
  }).catch(() => null);
}

/** Waveform player for an audio result (wavesurfer.js): play, seek, zoom, download. The
 * waveform is also a slider: Space plays, the arrow keys move by 5 seconds. */
export function AudioPreview({
  url,
  filename,
  className = "",
  autoPlay = false,
  bare = false,
  seekChannel,
}: {
  url: string;
  filename?: string;
  className?: string;
  autoPlay?: boolean;
  /** Under a result bar that already names the file and saves it: no name, no Download. */
  bare?: boolean;
  /** Seek requests on this channel (a transcript's timestamps) move this player. */
  seekChannel?: string;
}) {
  const { t } = useI18n();
  const resolved = mediaUrl(url);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const playerRef = useRef<WaveSurfer | null>(null);
  const [state, setState] = useState<{
    url: string;
    duration: number;
    time: number;
    playing: boolean;
    failed: boolean;
  } | null>(null);
  const [zoom, setZoom] = useState(0);
  const [speed, setSpeed] = useState(1);
  const [repeat, setRepeat] = useState(false);
  const fallback = useRef<HTMLAudioElement>(null);
  const [unplayable, setUnplayable] = useState("");
  const [facts, setFacts] = useState<{ url: string; of: Waveform } | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    let disposed = false;
    let player: WaveSurfer | null = null;
    const request = new AbortController();
    const quiet = () => player?.pause();
    const applyGain = () => {
      player?.setVolume(playbackGain());
      if (fallback.current) fallback.current.volume = playbackGain();
    };
    const unsubscribe = subscribeVolume(applyGain);
    void Promise.all([import("wavesurfer.js"), waveformOf(resolved, request.signal)]).then(
      ([{ default: WaveSurferClass }, waveform]) => {
        if (disposed) return;
        if (waveform) setFacts({ url: resolved, of: waveform });
        const styles = getComputedStyle(container);
        player = WaveSurferClass.create({
          container,
          url: resolved,
          ...(waveform && { peaks: [waveform.peaks], duration: waveform.duration }),
          height: 96,
          waveColor: styles.getPropertyValue("--rf-text-dim").trim() || "#777",
          progressColor: styles.getPropertyValue("--rf-accent").trim() || "#e8732c",
          cursorColor: styles.getPropertyValue("--rf-text").trim() || "#ddd",
          barWidth: 2,
          barGap: 1,
          barRadius: 2,
          normalize: true,
          dragToSeek: true,
          autoplay: autoPlay,
        });
        playerRef.current = player;
        applyGain();
        const update = (patch: Partial<NonNullable<typeof state>>) =>
          setState((prev) => ({
            url: resolved,
            duration: prev?.url === resolved ? prev.duration : 0,
            time: prev?.url === resolved ? prev.time : 0,
            playing: prev?.url === resolved ? prev.playing : false,
            failed: false,
            ...patch,
          }));
        player.on("ready", (duration) => {
          applyGain();
          update({ duration });
        });
        player.on("timeupdate", (time) => update({ time }));
        player.on("play", () => {
          claimPlayback(quiet);
          update({ playing: true });
        });
        player.on("pause", () => update({ playing: false }));
        player.on("finish", () => update({ playing: false }));
        player.on("error", () => update({ failed: true }));
      },
    );
    return () => {
      disposed = true;
      request.abort();
      releasePlayback(quiet);
      unsubscribe();
      player?.destroy();
      playerRef.current = null;
      // The next player (another file, or this page shown again) starts anew.
      setState(null);
      setZoom(0);
      setSpeed(1);
      setRepeat(false);
    };
  }, [resolved, autoPlay]);

  useEffect(() => {
    if (!seekChannel) return;
    const onSeek = (event: Event) => {
      const seconds = seekFor(event, seekChannel);
      if (seconds === null || !playerRef.current) return;
      playerRef.current.setTime(seconds);
      void playerRef.current.play().catch(() => {}); // The browser may ask for a click first.
    };
    window.addEventListener(SEEK_MEDIA, onSeek);
    return () => window.removeEventListener(SEEK_MEDIA, onSeek);
  }, [seekChannel]);

  const current = state?.url === resolved ? state : null;
  const ready = Boolean(current?.duration && !current.failed);
  const control = "rf-btn-secondary grid size-8 shrink-0 place-items-center disabled:opacity-50";
  const jump = (amount: number) =>
    playerRef.current?.setTime(
      Math.min(
        current?.duration ?? 0,
        Math.max(0, (playerRef.current?.getCurrentTime() ?? 0) + amount),
      ),
    );
  if (unplayable === resolved)
    return (
      <div className={`rounded-xl bg-[var(--rf-bg-input)] ${className}`} data-media-preview="audio">
        <MediaMissing kind="audio" className="min-h-40" />
      </div>
    );

  return (
    <div
      className={`rf-panel rounded-xl p-4 space-y-3 w-full ${className}`}
      data-media-preview="audio"
    >
      {!bare && (
        <div className="flex items-center gap-2 text-xs font-medium text-[var(--rf-text-muted)]">
          <Music className="w-4 h-4 text-[var(--rf-accent-text)] shrink-0" />
          <span className="truncate">{filename || t("Audio")}</span>
        </div>
      )}
      <div
        ref={containerRef}
        hidden={current?.failed}
        role="slider"
        tabIndex={ready ? 0 : -1}
        aria-label={t("Seek")}
        aria-valuemin={0}
        aria-valuemax={Math.round(current?.duration ?? 0)}
        aria-valuenow={Math.round(current?.time ?? 0)}
        aria-valuetext={clock(current?.time ?? 0)}
        aria-busy={!ready}
        onKeyDown={(event) => {
          const keys: Record<string, () => void> = {
            " ": () => void playerRef.current?.playPause().catch(() => {}),
            ArrowLeft: () => jump(-5),
            ArrowRight: () => jump(5),
            Home: () => playerRef.current?.setTime(0),
            End: () => jump(Infinity),
          };
          if (!ready || !keys[event.key] || event.ctrlKey || event.altKey || event.metaKey) return;
          event.preventDefault();
          event.stopPropagation();
          keys[event.key]();
        }}
        className={`w-full min-h-24 rounded-lg bg-[var(--rf-bg-input)] outline-none focus-visible:ring-2 focus-visible:ring-[var(--rf-accent)] ${
          ready ? "cursor-pointer" : "animate-pulse"
        }`}
      />
      {current?.failed && (
        <audio
          ref={fallback}
          src={resolved}
          controls
          onLoadedMetadata={(e) => {
            e.currentTarget.volume = playbackGain();
          }}
          onError={() => setUnplayable(resolved)}
          className="w-full"
        >
          <track kind="captions" />
        </audio>
      )}
      {!current?.failed && (
        <>
          <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--rf-text-muted)]">
            <div className="flex items-center gap-1">
              <button
                type="button"
                className={control}
                title={t("Restart")}
                aria-label={t("Restart")}
                disabled={!ready}
                onClick={() => playerRef.current?.setTime(0)}
              >
                <SkipBack className="size-4" />
              </button>
              <button
                type="button"
                className={control}
                title="−10 s"
                aria-label="−10 s"
                disabled={!ready}
                onClick={() => jump(-10)}
              >
                <RotateCcw className="size-4" />
              </button>
              <button
                type="button"
                disabled={!ready}
                onClick={() => void playerRef.current?.playPause().catch(() => {})}
                className="rf-btn-primary grid h-8 w-8 shrink-0 cursor-pointer place-items-center disabled:opacity-50"
                title={current?.playing ? t("Pause") : t("Play")}
                aria-label={current?.playing ? t("Pause") : t("Play")}
              >
                {current?.playing ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              </button>
              <button
                type="button"
                className={control}
                title="+10 s"
                aria-label="+10 s"
                disabled={!ready}
                onClick={() => jump(10)}
              >
                <RotateCw className="size-4" />
              </button>
              <button
                type="button"
                className={
                  control + " aria-pressed:text-[var(--rf-accent-text)] aria-pressed:ring-1"
                }
                aria-pressed={repeat}
                title={t("Repeat")}
                aria-label={t("Repeat")}
                disabled={!ready}
                onClick={() => {
                  const media = playerRef.current?.getMediaElement();
                  if (media) {
                    media.loop = !repeat;
                    setRepeat(media.loop);
                  }
                }}
              >
                <Repeat className="size-4" />
              </button>
            </div>
            <span className="font-mono whitespace-nowrap tabular-nums">
              {clock(current?.time ?? 0)} / {clock(current?.duration ?? 0)}
            </span>
            {facts?.url === resolved && (
              <span className="ml-auto">{describeSound(facts.of, t)}</span>
            )}
          </div>
        </>
      )}
      <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--rf-text-muted)]">
        {!current?.failed && (
          <>
            <select
              className="rf-input h-8 w-auto px-2"
              disabled={!ready}
              aria-label={t("Speed")}
              title={t("Speed")}
              value={speed}
              onChange={(e) => {
                const rate = Number(e.target.value);
                playerRef.current?.setPlaybackRate(rate, true);
                setSpeed(rate);
              }}
            >
              {[0.5, 0.75, 1, 1.25, 1.5, 2].map((rate) => (
                <option key={rate} value={rate}>
                  {rate}×
                </option>
              ))}
            </select>
            <label className="flex items-center gap-1.5" title={t("Zoom")}>
              <ZoomIn className="w-3.5 h-3.5" />
              <input
                type="range"
                min={0}
                max={400}
                step={10}
                value={zoom}
                disabled={!ready}
                onChange={(e) => {
                  const value = Number(e.target.value);
                  setZoom(value);
                  playerRef.current?.zoom(value);
                }}
                className="w-16 accent-[var(--rf-accent)]"
                aria-label={t("Zoom")}
              />
            </label>
            <div className="ml-auto">
              <PlaybackVolume />
            </div>
          </>
        )}
        {!bare && (
          <DownloadLink
            url={url}
            filename={filename || "audio"}
            className={`rf-btn-secondary inline-flex min-h-8 items-center gap-1.5 px-2.5 ${current?.failed ? "ml-auto" : ""}`}
          >
            <Download className="w-3.5 h-3.5" />
            <span>{t("Download")}</span>
          </DownloadLink>
        )}
      </div>
    </div>
  );
}
