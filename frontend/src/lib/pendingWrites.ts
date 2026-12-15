/**
 * Settings writes the server must apply in order (sampling overrides, a reuse's
 * replayed values). Each write starts after the previous one settles, so the
 * last edit is the one the server keeps, and a run can wait for every write
 * still in flight before it reads the settings it sends.
 */
let tail: Promise<unknown> = Promise.resolve();
let pending = 0;

/** Run ``write`` after every write queued before it; resolves with its result. */
export function queueWrite<T>(write: () => Promise<T>): Promise<T> {
  pending += 1;
  const run = tail.then(write, write);
  tail = run.then(
    () => undefined,
    () => undefined,
  );
  void tail.then(() => {
    pending -= 1;
  });
  return run;
}

/** Resolves once no write is queued or running, including ones queued meanwhile. */
export async function writesSettled(): Promise<void> {
  let seen: Promise<unknown>;
  do {
    seen = tail;
    await seen;
  } while (seen !== tail);
}

/** How many writes are queued or running. */
export function pendingWrites(): number {
  return pending;
}
