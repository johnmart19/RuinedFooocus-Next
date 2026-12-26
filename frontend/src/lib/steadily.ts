/** Shows something that changes many times a second at most every ``every`` ms.
 *
 * A chat reply arrives in up to 100 pieces a second, and each one shown reads and draws the
 * whole reply again. ``soon`` asks for the newest state, ``now`` shows what still waits. */
export function steadily(show: () => void, every = 50) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const run = () => {
    timer = undefined;
    show();
  };
  return {
    soon() {
      timer ??= setTimeout(run, every);
    },
    now() {
      if (timer === undefined) return;
      clearTimeout(timer);
      run();
    },
  };
}
