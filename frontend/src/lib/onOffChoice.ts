const OFF = new Set(["off", "disable", "disabled", "false", "no"]);
const ON = new Set(["on", "enable", "enabled", "true", "yes"]);

/** A list of only "off" and one other choice is a tick box: which value is which. */
export function onOffChoice(
  choices: readonly unknown[] | undefined,
): { on: string; off: string; plain: boolean } | null {
  if (choices?.length !== 2) return null;
  const [a, b] = choices.map(String);
  const off = OFF.has(a.toLowerCase()) ? a : OFF.has(b.toLowerCase()) ? b : null;
  if (off === null) return null;
  const on = off === a ? b : a;
  // plain: "enable" says nothing more than the tick; "flash_attention" does.
  return OFF.has(on.toLowerCase()) ? null : { on, off, plain: ON.has(on.toLowerCase()) };
}
