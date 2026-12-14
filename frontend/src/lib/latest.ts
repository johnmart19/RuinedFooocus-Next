/**
 * Keeps only the newest of overlapping requests: each `start()` returns a token, and
 * `isCurrent(token)` is false once a later request has started. Late answers (and
 * late errors) of earlier requests are then ignored instead of overwriting newer ones.
 */
export function latestOnly() {
  let newest = 0;
  return {
    start(): number {
      newest += 1;
      return newest;
    },
    isCurrent(token: number): boolean {
      return token === newest;
    },
  };
}
