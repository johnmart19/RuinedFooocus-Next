// Voice chat in the browser: record the microphone as WAV (the backend transcribes
// it with audio.cpp) and split a reply into parts that are read aloud in order.

export type Recording = {
  /** Stops recording; resolves with the clip as 16-bit mono WAV. */
  stop: () => Promise<Blob>;
  /** Drops the recording without a clip. */
  cancel: () => void;
};

export type RecordOptions = {
  /** Called with the input level (0-1) about 20 times a second. */
  onLevel?: (level: number) => void;
  /** Stop by itself after this much silence once speech was heard (voice mode). */
  silenceMs?: number;
  /** Called when the silence stop fires; the clip comes from stop(). */
  onSilence?: () => void;
  /** Longest clip in milliseconds. */
  maxMs?: number;
};

// Speech louder than this RMS starts the silence timer; quieter is silence.
const SPEECH_LEVEL = 0.02;

export function encodeWav(samples: Float32Array, rate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const text = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const value = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, value < 0 ? value * 0x8000 : value * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export async function startRecording(options: RecordOptions = {}): Promise<Recording> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
  });
  const context = new AudioContext();
  const source = context.createMediaStreamSource(stream);
  // ScriptProcessor is deprecated but runs everywhere (WebView2, Chromium, Firefox)
  // without serving a separate worklet file.
  const processor = context.createScriptProcessor(4096, 1, 1);
  const chunks: Float32Array[] = [];
  const started = performance.now();
  let heard = false;
  let quietSince = 0;
  let done = false;
  processor.onaudioprocess = (event) => {
    if (done) return;
    const input = event.inputBuffer.getChannelData(0);
    chunks.push(new Float32Array(input));
    let sum = 0;
    for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
    const level = Math.sqrt(sum / input.length);
    options.onLevel?.(Math.min(1, level * 8));
    const now = performance.now();
    if (level > SPEECH_LEVEL) {
      heard = true;
      quietSince = 0;
    } else if (heard && options.silenceMs) {
      quietSince ||= now;
      if (now - quietSince > options.silenceMs) options.onSilence?.();
    }
    if (options.maxMs && now - started > options.maxMs) options.onSilence?.();
  };
  source.connect(processor);
  processor.connect(context.destination);

  const close = () => {
    done = true;
    processor.disconnect();
    source.disconnect();
    stream.getTracks().forEach((track) => track.stop());
    void context.close();
  };
  return {
    stop: async () => {
      close();
      const length = chunks.reduce((total, chunk) => total + chunk.length, 0);
      const samples = new Float32Array(length);
      let offset = 0;
      for (const chunk of chunks) {
        samples.set(chunk, offset);
        offset += chunk.length;
      }
      return encodeWav(samples, context.sampleRate);
    },
    cancel: close,
  };
}

/** A reply in parts of whole sentences, each at most ``limit`` characters, so the
 * first part plays while the next is made. */
export function speechParts(text: string, limit = 280): string[] {
  const sentences = text.match(/[^.!?。！？\n]+[.!?。！？]*\s*/g) ?? [];
  const parts: string[] = [];
  let current = "";
  for (const sentence of sentences) {
    const piece = sentence.trim();
    if (!piece) continue;
    if (current && current.length + piece.length + 1 > limit) {
      parts.push(current);
      current = "";
    }
    if (piece.length > limit) {
      for (let i = 0; i < piece.length; i += limit) parts.push(piece.slice(i, i + limit));
      continue;
    }
    current = current ? `${current} ${piece}` : piece;
  }
  if (current) parts.push(current);
  return parts;
}

/** The language to read a reply in: Japanese or Chinese by their script, else the
 * app's language when the voice model has it, else English. */
export function speechLanguage(text: string, appLanguage: string, available: string[]): string {
  if (/[\u3040-\u30ff]/.test(text)) return "ja";
  if (/[\u4e00-\u9fff]/.test(text)) return "zh";
  const code = appLanguage.toLowerCase();
  const base = code.split("-")[0];
  const match = available.find((item) => {
    const lower = item.toLowerCase();
    return lower === code || lower.split("-")[0] === base;
  });
  return match ? base === "en" ? match : base : "en";
}
