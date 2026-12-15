import { effectiveReader, isOptionActive, type OptionGate } from "./workspaceCapabilities.ts";

/** A ComfyUI workflow row's option as the image Editor's workflow panel gets it. */
export interface PanelOption {
  name: string;
  default?: unknown;
  requires?: OptionGate[];
  requires_all?: OptionGate[];
}

/**
 * The image Editor's workflow settings that apply now (an untouched switch or choice
 * counts as its default) and the values it sends: only those set by the user among
 * the ones shown, as ``model_options[template]``.
 */
export function panelSelection<T extends PanelOption>(
  template: string,
  options: T[],
  values: Record<string, unknown>,
): { shown: T[]; sent: Record<string, unknown> } {
  const read = effectiveReader(
    options.map((option) => ({ ...option, targets: [{ template, key: option.name }] })),
    (_template, key) => values[key],
  );
  const shown = options.filter((option) => isOptionActive(option, read));
  const sent = Object.fromEntries(
    shown
      .filter((option) => option.name in values)
      .map((option) => [option.name, values[option.name]]),
  );
  return { shown, sent };
}
