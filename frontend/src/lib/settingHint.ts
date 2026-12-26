/** A setting's explanation in two parts: its first sentence, shown, and the rest, which the
 * (i) beside it opens. */
export function splitHint(text: string): { first: string; rest: string } {
  const whole = text.trim();
  // Not after "e.g." and the like, nor inside brackets; Chinese and Japanese put no space
  // after a sentence.
  const end =
    /(?<!\b(?:e\.g|i\.e|vs|etc|z\.B|d\.h|p\.ex|bijv|np|т\.е|т\.д)\.)(?:(?<=[.!?])\s+|(?<=[。！？])\s*)(?=\S)(?![^()（）]*[)）])/iu.exec(
      whole,
    );
  if (!end) return { first: whole, rest: "" };
  return { first: whole.slice(0, end.index), rest: whole.slice(end.index).trim() };
}
