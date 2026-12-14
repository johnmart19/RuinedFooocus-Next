import { useSyncExternalStore } from "react";

/** What the page shows about speech playing while it generates. */
export interface StreamState {
  /** The job whose audio is playing (or queued), or null. */
  jobId: number | null;
  /** Chunks received so far. */
  chunks: number;
  /** True while chunks are still scheduled to play. */
  playing: boolean;
}

const IDLE: StreamState = { jobId: null, chunks: 0, playing: false };

/**
 * Plays audio.cpp's streamed speech: each chunk is a small WAV, decoded and
 * scheduled right after the previous one so playback is gapless and in order
 * even when decoding finishes out of order. One job plays at a time.
 */
class StreamPlayer {
  private ctx: AudioContext | null = null;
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

  push(jobId: number, index: number, base64: string) {
    if (this.state.jobId !== jobId) {
      this.stop();
      this.set({ jobId, chunks: 0, playing: true });
    }
    this.set({ chunks: this.state.chunks + 1, playing: true });
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    // Chained, so chunk n is scheduled after chunk n-1 whatever decodes first.
    this.queue = this.queue.then(async () => {
      if (this.state.jobId !== jobId) return;
      const ctx = (this.ctx ??= new AudioContext());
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
      source.connect(ctx.destination);
      const start = Math.max(ctx.currentTime + 0.05, this.next);
      source.start(start);
      this.next = start + buffer.duration;
      this.sources.add(source);
      source.onended = () => {
        this.sources.delete(source);
        if (this.sources.size === 0 && this.state.jobId === jobId) this.set({ playing: false });
      };
      void index;
    });
  }

  /** Stop playing and forget the job (cancel, a new job, or the user's Stop). */
  stop(jobId?: number) {
    if (jobId !== undefined && this.state.jobId !== jobId) return;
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

export function useStreamState(): StreamState {
  return useSyncExternalStore(streamPlayer.subscribe, streamPlayer.snapshot, streamPlayer.snapshot);
}
