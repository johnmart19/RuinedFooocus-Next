/** Two runs per model: the first loads it, so only the last one is compared. */
export const RUNS = 2;

export interface CompareResult {
  seconds: number;
  memory: number | null;
  image: string | null;
}

/** How much faster (positive) or slower the second model is, in percent. Within 2% is
 * measuring noise. */
export const speedChange = (first: number, second: number): number => {
  const change = first > 0 ? Math.round(((first - second) / first) * 100) : 0;
  return Math.abs(change) < 2 ? 0 : change;
};

const stem = (name: string): string =>
  name
    .replace(/^.*[\\/]/, "")
    .replace(/\.(safetensors|gguf|sft)$/i, "")
    .replace(/[._-](fp16|bf16|int8|fp8)$/i, "")
    .toLowerCase();

/** The model to offer first: this model's own smaller copy, or its original. */
export const counterpart = (name: string, others: string[]): string =>
  others.find((other) => other !== name && stem(other) === stem(name)) || "";
