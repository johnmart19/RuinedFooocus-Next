/** A small Standard MIDI File reader (formats 0 and 1): notes with times in
 * seconds, following tempo changes. Enough to play a generated piece. */

export interface MidiNote {
  time: number;
  duration: number;
  pitch: number;
  velocity: number;
  channel: number;
}

export interface MidiSong {
  notes: MidiNote[];
  duration: number;
}

export function parseMidi(data: Uint8Array): MidiSong {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  let pos = 0;
  const text = (n: number) => String.fromCharCode(...data.subarray(pos, pos + n));
  if (text(4) !== "MThd") throw new Error("Not a MIDI file");
  const headerLength = view.getUint32(4);
  const trackCount = view.getUint16(10);
  const division = view.getUint16(12);
  if (division & 0x8000) throw new Error("SMPTE time division is not supported");
  pos = 8 + headerLength;

  // Tempo changes apply to every track: collect them with all note events first.
  const tempos: { tick: number; usPerBeat: number }[] = [{ tick: 0, usPerBeat: 500000 }];
  const raw: { tick: number; on: boolean; pitch: number; velocity: number; channel: number }[] = [];

  for (let track = 0; track < trackCount && pos + 8 <= data.length; track++) {
    if (text(4) !== "MTrk") break;
    const end = pos + 8 + view.getUint32(pos + 4);
    pos += 8;
    let tick = 0;
    let status = 0;
    const varLen = () => {
      let value = 0;
      for (let i = 0; i < 4; i++) {
        const byte = data[pos++];
        value = (value << 7) | (byte & 0x7f);
        if (!(byte & 0x80)) break;
      }
      return value;
    };
    while (pos < end) {
      tick += varLen();
      let byte = data[pos];
      if (byte & 0x80) {
        status = byte;
        pos++;
      } else {
        byte = status; // running status: the data byte is not consumed here
      }
      const type = status & 0xf0;
      const channel = status & 0x0f;
      if (status === 0xff) {
        const meta = data[pos++];
        const length = varLen();
        if (meta === 0x51 && length === 3) {
          tempos.push({
            tick,
            usPerBeat: (data[pos] << 16) | (data[pos + 1] << 8) | data[pos + 2],
          });
        }
        pos += length;
      } else if (status === 0xf0 || status === 0xf7) {
        pos += varLen();
      } else if (type === 0x90 || type === 0x80) {
        const pitch = data[pos++];
        const velocity = data[pos++];
        raw.push({ tick, on: type === 0x90 && velocity > 0, pitch, velocity, channel });
      } else if (type === 0xc0 || type === 0xd0) {
        pos += 1;
      } else {
        pos += 2; // aftertouch, controllers, pitch bend
      }
    }
    pos = end;
  }

  tempos.sort((a, b) => a.tick - b.tick);
  const seconds = (tick: number) => {
    let time = 0;
    for (let i = 0; i < tempos.length; i++) {
      const start = tempos[i].tick;
      if (start >= tick) break;
      const stop = i + 1 < tempos.length ? Math.min(tempos[i + 1].tick, tick) : tick;
      // Two tempos at the same tick (the default and the file's first) span nothing.
      if (stop > start) time += ((stop - start) * tempos[i].usPerBeat) / 1e6 / division;
    }
    return time;
  };

  raw.sort((a, b) => a.tick - b.tick || Number(a.on) - Number(b.on));
  const open = new Map<string, { tick: number; velocity: number }[]>();
  const notes: MidiNote[] = [];
  for (const event of raw) {
    const key = `${event.channel}:${event.pitch}`;
    if (event.on) {
      const list = open.get(key) || [];
      list.push({ tick: event.tick, velocity: event.velocity });
      open.set(key, list);
    } else {
      const start = open.get(key)?.shift();
      if (!start) continue;
      const time = seconds(start.tick);
      notes.push({
        time,
        duration: Math.max(0.02, seconds(event.tick) - time),
        pitch: event.pitch,
        velocity: start.velocity / 127,
        channel: event.channel,
      });
    }
  }
  notes.sort((a, b) => a.time - b.time);
  const duration = notes.reduce((end, n) => Math.max(end, n.time + n.duration), 0);
  return { notes, duration };
}

/** Schedule the song on an audio context from `offset` seconds; returns a stop function. */
export function scheduleSong(
  ctx: BaseAudioContext,
  song: MidiSong,
  { start = ctx.currentTime, offset = 0, volume = 0.25 } = {},
): () => void {
  const master = ctx.createGain();
  master.gain.value = volume;
  master.connect(ctx.destination);
  const sources: AudioScheduledSourceNode[] = [];
  let noise: AudioBuffer | null = null;
  for (const note of song.notes) {
    if (note.time + note.duration < offset) continue;
    const at = start + Math.max(0, note.time - offset);
    const gain = ctx.createGain();
    gain.connect(master);
    if (note.channel === 9) {
      // General MIDI drums: a short filtered noise hit.
      if (!noise) {
        noise = ctx.createBuffer(1, Math.floor(ctx.sampleRate * 0.2), ctx.sampleRate);
        const samples = noise.getChannelData(0);
        for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
      }
      const src = ctx.createBufferSource();
      src.buffer = noise;
      gain.gain.setValueAtTime(note.velocity * 0.6, at);
      gain.gain.exponentialRampToValueAtTime(0.001, at + 0.15);
      src.connect(gain);
      src.start(at);
      src.stop(at + 0.2);
      sources.push(src);
      continue;
    }
    const osc = ctx.createOscillator();
    osc.type = "triangle";
    osc.frequency.value = 440 * Math.pow(2, (note.pitch - 69) / 12);
    const end = at + Math.max(0.05, note.duration - Math.max(0, offset - note.time));
    const peak = 0.4 * note.velocity;
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(peak, at + 0.01);
    gain.gain.setTargetAtTime(peak * 0.6, at + 0.01, 0.1);
    gain.gain.setTargetAtTime(0, end, 0.05);
    osc.connect(gain);
    osc.start(at);
    osc.stop(end + 0.3);
    sources.push(osc);
  }
  return () => {
    for (const src of sources) {
      try {
        src.stop();
      } catch {
        // already stopped
      }
    }
    master.disconnect();
  };
}

/** Render the song to a 16-bit stereo WAV file. */
export async function renderWav(song: MidiSong, sampleRate = 44100): Promise<Uint8Array> {
  const length = Math.ceil((song.duration + 1) * sampleRate);
  const ctx = new OfflineAudioContext(2, length, sampleRate);
  scheduleSong(ctx, song, { start: 0 });
  const buffer = await ctx.startRendering();
  return encodeWav(buffer);
}

export function encodeWav(buffer: AudioBuffer): Uint8Array {
  const channels = buffer.numberOfChannels;
  const frames = buffer.length;
  const bytes = new Uint8Array(44 + frames * channels * 2);
  const view = new DataView(bytes.buffer);
  const tag = (at: number, s: string) =>
    [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  tag(0, "RIFF");
  view.setUint32(4, 36 + frames * channels * 2, true);
  tag(8, "WAVE");
  tag(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, buffer.sampleRate, true);
  view.setUint32(28, buffer.sampleRate * channels * 2, true);
  view.setUint16(32, channels * 2, true);
  view.setUint16(34, 16, true);
  tag(36, "data");
  view.setUint32(40, frames * channels * 2, true);
  const data = Array.from({ length: channels }, (_, c) => buffer.getChannelData(c));
  let at = 44;
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < channels; c++) {
      const s = Math.max(-1, Math.min(1, data[c][i]));
      view.setInt16(at, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      at += 2;
    }
  }
  return bytes;
}
