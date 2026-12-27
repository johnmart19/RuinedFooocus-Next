import { useEffect, useRef, useState } from "react";
import { FileMusic, Play, Square, Download } from "lucide-react";
import { mediaUrl } from "@/api/client";
import { PlaybackVolume } from "./PlaybackVolume";
import { playbackGain, subscribeVolume } from "@/lib/playbackVolume";
import { useResultActions } from "@/hooks/useResultActions";
import { useI18n } from "@/i18n/useI18n";
import { claimPlayback, releasePlayback } from "@/lib/playbackFocus";
import { parseMidi, renderWav, scheduleSong, type MidiSong } from "@/lib/midi";
import { useAppStore } from "@/stores/useAppStore";

/** Play a MIDI result with a built-in synth, and save it as WAV. The synth is
 * simple (one tone for instruments, noise for drums): a sketch of the piece, not
 * a sound font; the MIDI file itself keeps every instrument for a music app. */
export function MidiPlayer({ url, filename }: { url: string; filename?: string }) {
  const { t } = useI18n();
  const actions = useResultActions();
  const pushToast = useAppStore((s) => s.pushToast);
  const [song, setSong] = useState<{ url: string; song: MidiSong | null } | null>(null);
  const [playing, setPlaying] = useState(false);
  const [position, setPosition] = useState(0);
  const [rendering, setRendering] = useState(false);
  const audio = useRef<{
    ctx: AudioContext;
    stop: () => void;
    quiet: () => void;
    startedAt: number;
  } | null>(null);
  const resolved = mediaUrl(url);

  useEffect(() => {
    let cancelled = false;
    fetch(resolved)
      .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(r.statusText))))
      .then((buf) => !cancelled && setSong({ url: resolved, song: parseMidi(new Uint8Array(buf)) }))
      .catch(() => !cancelled && setSong({ url: resolved, song: null }));
    return () => {
      cancelled = true;
    };
  }, [resolved]);

  const stop = () => {
    if (audio.current) releasePlayback(audio.current.quiet);
    audio.current?.stop();
    void audio.current?.ctx.close();
    audio.current = null;
    setPlaying(false);
  };
  // Stop on leaving the page or switching file.
  useEffect(() => stop, [resolved]);

  const current = song?.url === resolved ? song.song : undefined;

  useEffect(() => {
    if (!playing || !current) return;
    const timer = window.setInterval(() => {
      const run = audio.current;
      if (!run) return;
      const at = run.ctx.currentTime - run.startedAt;
      setPosition(Math.min(at, current.duration));
      if (at > current.duration + 0.5) stop();
    }, 200);
    return () => window.clearInterval(timer);
  }, [playing, current]);

  const play = () => {
    if (!current) return;
    stop();
    const ctx = new AudioContext();
    const startedAt = ctx.currentTime + 0.05;
    const gain = ctx.createGain();
    gain.gain.value = playbackGain();
    gain.connect(ctx.destination);
    const cancel = scheduleSong(ctx, current, { start: startedAt }, gain);
    const unsubscribe = subscribeVolume(() =>
      gain.gain.setTargetAtTime(playbackGain(), ctx.currentTime, 0.01),
    );
    claimPlayback(stop);
    audio.current = {
      ctx,
      quiet: stop,
      stop: () => {
        unsubscribe();
        cancel();
        gain.disconnect();
      },
      startedAt,
    };
    setPosition(0);
    setPlaying(true);
  };

  const saveWav = async () => {
    if (!current) return;
    setRendering(true);
    try {
      const wav = await renderWav(current);
      const base = (filename || "music.mid").replace(/\.(mid|midi)$/i, "");
      await actions.saveBytes(wav, `${base}.wav`);
    } catch (err) {
      pushToast(
        "error",
        t("Could not convert to {format}: {reason}", {
          format: "WAV",
          reason: err instanceof Error ? err.message : String(err),
        }),
      );
    } finally {
      setRendering(false);
    }
  };

  const clock = (s: number) =>
    `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

  return (
    <div className="rf-panel rounded-lg p-4 space-y-3 text-xs w-full" data-media-preview="midi">
      <div className="flex items-center gap-3">
        <FileMusic className="w-8 h-8 shrink-0 text-[var(--rf-text-muted)]" />
        <div className="min-w-0 flex-1">
          <div className="truncate font-medium" title={filename}>
            {filename || "MIDI"}
          </div>
          <div className="rf-hint">
            {current === undefined
              ? t("Loading...")
              : current === null
                ? t("This MIDI file could not be read.")
                : t("{notes} notes · {time}", {
                    notes: current.notes.length,
                    time: clock(current.duration),
                  })}
          </div>
        </div>
      </div>
      {current && (
        <>
          <div className="h-1.5 rounded-full bg-[var(--rf-bg-input)] overflow-hidden" aria-hidden>
            <div
              className="h-full bg-[var(--rf-accent)]"
              style={{ width: `${current.duration ? (position / current.duration) * 100 : 0}%` }}
            />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={playing ? stop : play}
              className="rf-btn-secondary min-h-8 px-3 inline-flex items-center gap-1.5 cursor-pointer"
            >
              {playing ? <Square className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{playing ? t("Stop") : t("Play")}</span>
            </button>
            <span className="font-mono text-[var(--rf-text-muted)]">
              {clock(position)} / {clock(current.duration)}
            </span>
            <PlaybackVolume />
            <button
              type="button"
              onClick={() => void saveWav()}
              disabled={rendering}
              className="rf-btn-secondary ml-auto min-h-8 px-3 inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <Download className="w-3.5 h-3.5" />
              <span>{rendering ? t("Rendering...") : t("Save as WAV")}</span>
            </button>
          </div>
          <div className="rf-hint">
            {t("A simple built-in synth; the MIDI file keeps every instrument for a music app.")}
          </div>
        </>
      )}
    </div>
  );
}
