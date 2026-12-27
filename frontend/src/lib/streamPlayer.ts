import { useSyncExternalStore } from "react";
import { claimPlayback, releasePlayback } from "./playbackFocus.ts";
import { playbackGain, subscribeVolume } from "./playbackVolume.ts";

/** What the page shows about speech playing while it generates. */
interface StreamState {
  /** The job whose audio is playing (or queued), or null. */
  jobId: number | null;
  /** Chunks received so far. */
  chunks: number;
  /** True while chunks are still scheduled to play. */
  playing: boolean;
}

const IDLE: StreamState = { jobId: null, chunks: 0, playing: false };

/** The part of the Web Audio API the player uses (a stand-in in tests). */
export type AudioContextLike = Pick<
  AudioContext,
  "state" | "currentTime" | "destination" | "resume" | "decodeAudioData" | "createBufferSource"
> &
  Partial<Pick<AudioContext, "createGain">>;

/**
 * Plays audio.cpp's streamed speech: each chunk is a small WAV, decoded and
 * scheduled right after the previous one so playback is gapless and in order
 * even when decoding finishes out of order. One job plays at a time.
 *
 * Stopping playback (or a cancel) silences that job for good: its later chunks
 * are ignored while generation and saving go on. A repeated chunk plays once.
 */
export class StreamPlayer {
  private createContext: () => AudioContextLike;

  constructor(createContext: () => AudioContextLike = () => new AudioContext()) {
    this.createContext = createContext;
  }

  private ctx: AudioContextLike | null = null;
  private gain: GainNode | null = null;
  setVolume = () => {
    if (this.gain && this.ctx)
      this.gain.gain.setTargetAtTime(playbackGain(), this.ctx.currentTime, 0.01);
  };
  private silenced = new Set<number>();
  private played = new Set<number>();
  private next = 0;
  private queue: Promise<void> = Promise.resolve();
  private sources = new Set<AudioBufferSourceNode>();
  private state: StreamState = IDLE;
  private listeners = new Set<() => void>();

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  snapshot = () => this.state;

  private set(next: Partial<StreamState>) {
    this.state = { ...this.state, ...next };
    for (const listener of this.listeners) listener();
  }

  /** A job was queued. The backend counts its jobs from 1 again after a restart: what is
   * known of an earlier job with this number is not about this one. */
  begin(jobId: number) {
    this.silenced.delete(jobId);
    if (this.state.jobId === jobId) this.halt();
  }

  push(jobId: number, index: number, base64: string) {
    if (this.silenced.has(jobId)) return;
    if (this.state.jobId !== jobId) {
      this.halt();
      this.played.clear();
      this.set({ jobId, chunks: 0, playing: true });
      this.quiet = () => this.stop(jobId);
      claimPlayback(this.quiet);
    }
    if (this.played.has(index)) return;
    this.played.add(index);
    this.set({ chunks: this.state.chunks + 1, playing: true });
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    // Chained, so chunk n is scheduled after chunk n-1 whatever decodes first.
    this.queue = this.queue.then(async () => {
      if (this.state.jobId !== jobId) return;
      const ctx = (this.ctx ??= this.createContext());
      if (ctx.state === "suspended") await ctx.resume().catch(() => {});
      let buffer: AudioBuffer;
      try {
        buffer = await ctx.decodeAudioData(bytes.buffer.slice(0));
      } catch {
        return; // A malformed chunk is skipped; the saved result is complete.
      }
      if (this.state.jobId !== jobId) return;
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      if (!this.gain && ctx.createGain) {
        this.gain = ctx.createGain();
        this.gain.gain.value = playbackGain();
        this.gain.connect(ctx.destination);
      }
      source.connect(this.gain ?? ctx.destination);
      const start = Math.max(ctx.currentTime + 0.05, this.next);
      source.start(start);
      this.next = start + buffer.duration;
      this.sources.add(source);
      source.onended = () => {
        this.sources.delete(source);
        if (this.sources.size === 0 && this.state.jobId === jobId) this.set({ playing: false });
      };
    });
  }

  /** Stop playback of a job (the user's Stop playback, or its cancel or failure):
   * it stays silent for the rest of its run. Generation is not affected. */
  stop(jobId: number) {
    this.silenced.add(jobId);
    if (this.silenced.size > 50) this.silenced.delete(this.silenced.values().next().value!);
    if (this.state.jobId === jobId) this.halt();
  }

  /** Resolves when every chunk pushed so far has been scheduled (for tests). */
  settled(): Promise<void> {
    return this.queue;
  }

  private quiet = () => {};

  private halt() {
    releasePlayback(this.quiet);
    for (const source of this.sources) {
      try {
        source.stop();
      } catch {
        /* already ended */
      }
    }
    this.sources.clear();
    this.next = 0;
    this.queue = Promise.resolve();
    this.set(IDLE);
  }
}

export const streamPlayer = new StreamPlayer();
subscribeVolume(streamPlayer.setVolume);

export function useStreamState(): StreamState {
  return useSyncExternalStore(streamPlayer.subscribe, streamPlayer.snapshot, streamPlayer.snapshot);
}
