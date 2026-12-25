import { useEffect, useRef, useState } from "react";
import { Download, Music, Pause, Play, ZoomIn } from "lucide-react";
import type WaveSurfer from "wavesurfer.js";

import { mediaUrl } from "@/api/client";
import { DownloadLink } from "@/components/media/DownloadLink";
import { MediaMissing } from "@/components/media/MediaImage";
import { useI18n } from "@/i18n/useI18n";
import { SEEK_MEDIA, seekFor } from "@/lib/seekMedia";

const clock = (seconds: number) => {
  const whole = Math.max(0, Math.floor(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
};

/** Waveform player for an audio result (wavesurfer.js): play, seek, zoom, download. */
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
  const [unplayable, setUnplayable] = useState("");

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    let disposed = false;
    let player: WaveSurfer | null = null;
    void import("wavesurfer.js").then(({ default: WaveSurferClass }) => {
      if (disposed) return;
      const styles = getComputedStyle(container);
      player = WaveSurferClass.create({
        container,
        url: resolved,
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
      const update = (patch: Partial<NonNullable<typeof state>>) =>
        setState((prev) => ({
          url: resolved,
          duration: prev?.url === resolved ? prev.duration : 0,
          time: prev?.url === resolved ? prev.time : 0,
          playing: prev?.url === resolved ? prev.playing : false,
          failed: false,
          ...patch,
        }));
      player.on("ready", (duration) => update({ duration }));
      player.on("timeupdate", (time) => update({ time }));
      player.on("play", () => update({ playing: true }));
      player.on("pause", () => update({ playing: false }));
      player.on("finish", () => update({ playing: false }));
      player.on("error", () => update({ failed: true }));
    });
    return () => {
      disposed = true;
      player?.destroy();
      playerRef.current = null;
      // The next player (another file, or this page shown again) starts anew.
      setState(null);
      setZoom(0);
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
  const ready = Boolean(current?.duration);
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
      <div ref={containerRef} className="w-full min-h-24 rounded-lg bg-[var(--rf-bg-input)]" />
      {current?.failed && (
        <audio src={resolved} controls onError={() => setUnplayable(resolved)} className="w-full">
          <track kind="captions" />
        </audio>
      )}
      <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--rf-text-muted)]">
        <button
          type="button"
          disabled={!ready}
          onClick={() => void playerRef.current?.playPause()}
          className="rf-btn-primary grid h-8 w-8 shrink-0 cursor-pointer place-items-center disabled:opacity-50"
          title={current?.playing ? t("Pause") : t("Play")}
          aria-label={current?.playing ? t("Pause") : t("Play")}
        >
          {current?.playing ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
        </button>
        <span className="font-mono whitespace-nowrap tabular-nums">
          {clock(current?.time ?? 0)} / {clock(current?.duration ?? 0)}
        </span>
        <label className="flex items-center gap-1.5 ml-auto" title={t("Zoom")}>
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
            className="w-24 accent-[var(--rf-accent)]"
            aria-label={t("Zoom")}
          />
        </label>
        {!bare && (
          <DownloadLink
            url={url}
            filename={filename || "audio"}
            className="rf-btn-secondary inline-flex min-h-8 items-center gap-1.5 px-2.5"
          >
            <Download className="w-3.5 h-3.5" />
            <span>{t("Download")}</span>
          </DownloadLink>
        )}
      </div>
    </div>
  );
}
