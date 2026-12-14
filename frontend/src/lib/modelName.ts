/** "audiocpp:kokoro_82m_q8_0@tts" reads as "kokoro_82m_q8_0". */
export function modelName(model: unknown): string {
  return String(model ?? "")
    .replace(/^audiocpp:/, "")
    .replace(/@[a-z_]+$/, "");
}
