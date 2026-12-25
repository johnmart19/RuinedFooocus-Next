/** A file's bytes; ``onProgress`` hears how much is there (0 to 1). */
export async function readWithProgress(
  url: string,
  onProgress: (share: number) => void,
): Promise<ArrayBuffer> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = total > 4_000_000 ? response.body?.getReader() : undefined;
  if (!reader) return response.arrayBuffer();
  // Written into one buffer: joining the pieces afterwards needs the memory twice.
  let bytes = new Uint8Array(total);
  let at = 0;
  let told = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > bytes.length) {
      const larger = new Uint8Array(Math.max(bytes.length * 2, at + value.length));
      larger.set(bytes.subarray(0, at));
      bytes = larger;
    }
    bytes.set(value, at);
    at += value.length;
    if (at / total - told >= 0.02) onProgress((told = Math.min(1, at / total)));
  }
  return at === bytes.length ? bytes.buffer : bytes.slice(0, at).buffer;
}
