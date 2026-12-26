// Names people can read for chat model files and their helper files.

/** A model file's name without its ending and part number. */
export const fileTitle = (file: string) =>
  file
    .replace(/^.*[\\/]/, "")
    .replace(/\.gguf$/i, "")
    .replace(/-\d{5}-of-\d{5}$/, "");

const PRECISION = /[-_.]((?:UD-)?I?Q\d\w*|MXFP\d|BF16|F16|F32)$/i;

/** "GPT-OSS 20B (MXFP4 · ~13 GB · Tools)" in two: the name with its size, then the rest. */
export function catalogueTitle(group: string, variant: string): { label: string; detail?: string } {
  const [size, ...rest] = variant.split(" · ");
  return { label: `${group} (${size})`, detail: rest.join(" · ") || undefined };
}

const DRAFTER_KINDS: Array<[RegExp, string]> = [
  [/(^|[-_.])mtp([-_.]|$)/i, "MTP"],
  [/dspark/i, "DSpark"],
  [/dflash[-_]?2/i, "DFlash 2"],
  [/dflash/i, "DFlash"],
  [/eagle[-_]?3/i, "EAGLE-3"],
];

/** What kind of drafter each file is ("DFlash (Q8_0)"), by file; the model it belongs to
 * is known already. Two that would read the same keep their file names. */
export function drafterTitles(files: string[]): Record<string, string> {
  const titles = files.map((file) => {
    const stem = fileTitle(file);
    const kind = DRAFTER_KINDS.find(([pattern]) => pattern.test(stem))?.[1];
    const precision = PRECISION.exec(stem)?.[1];
    return !kind ? stem : precision ? `${kind} (${precision})` : kind;
  });
  return Object.fromEntries(
    files.map((file, i) => [
      file,
      titles.filter((title) => title === titles[i]).length > 1 ? fileTitle(file) : titles[i],
    ]),
  );
}

/** A projector by the model it was made for: "mmproj-Qwen3.5-9B-F16.gguf" is
 * "Qwen3.5-9B (F16)". */
export function projectorTitle(file: string): string {
  const stem = fileTitle(file).replace(/^(.*-)?mmproj[-_](model[-_])?/i, (_, before) =>
    // "llava-mmproj-model-f16" has the model's name in front.
    /mmproj[-_](model[-_])?(b?f16|f32|q\d\w*)$/i.test(fileTitle(file)) ? (before ?? "") : "",
  );
  const precision = PRECISION.exec(`-${stem}`)?.[1];
  const name = precision ? stem.slice(0, -precision.length).replace(/[-_.]+$/, "") : stem;
  return name ? (precision ? `${name} (${precision})` : name) : fileTitle(file);
}

/** A model's name in a sentence: without its quantization ("gemma 4 26B A4B it (UD-Q4_K_XL)"). */
export function plainModelName(title: string): string {
  return title
    .replace(/\s*\([^()]*\)$/, "")
    .replace(/[-_. ](UD-)?(I?Q\d\w*|B?F16|F32|MXFP4)$/i, "");
}

/** The size in a catalogue label ("Q4_K_M · ~4 GiB VRAM · Download (2.1 GB)"), else "". */
export const downloadSize = (label: string) => /Download \(([^)]+)\)/.exec(label)?.[1] ?? "";
