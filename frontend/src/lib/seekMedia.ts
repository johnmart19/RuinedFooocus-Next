/** Ask the player on a channel (the Editor's source) to jump to a time and play:
 * a transcript row's timestamp takes you to that moment of the recording. */
export const SEEK_MEDIA = "rf:seek-media";

export function seekMedia(channel: string, seconds: number): void {
  window.dispatchEvent(new CustomEvent(SEEK_MEDIA, { detail: { channel, seconds } }));
}

/** The seconds a seek request asks of this channel, or null. */
export function seekFor(event: Event, channel: string | undefined): number | null {
  const detail = (event as CustomEvent).detail as { channel?: string; seconds?: number };
  return channel && detail?.channel === channel && Number.isFinite(detail.seconds)
    ? Number(detail.seconds)
    : null;
}
