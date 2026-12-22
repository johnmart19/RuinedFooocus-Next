import { addTriggerWords, hasTriggerWords, removeTriggerWords } from "./triggerWords.ts";

export interface LoraPhrase {
  label: string;
  words: string;
}

export type LoraPlace = "" | "left" | "middle" | "right";

const tags = (words: string): string[] =>
  words
    .split(",")
    .map((tag) => tag.trim())
    .filter(Boolean);

/** The preset a text holds, maybe edited: the one with most of its tags there, from half on. */
export const presetIn = (text: string, presets: LoraPhrase[]): number => {
  let best = -1;
  let share = 0.5;
  presets.forEach(({ words }, index) => {
    const all = tags(words);
    const found = all.filter((tag) => hasTriggerWords(text, tag)).length / Math.max(all.length, 1);
    if (found >= share && (best < 0 || found > share)) {
      best = index;
      share = found;
    }
  });
  return best;
};

/** The text with this preset in place of the one it held; -1 takes the old one out. */
export const withPreset = (text: string, presets: LoraPhrase[], index: number): string => {
  const old = presets[presetIn(text, presets)];
  const next = presets[index];
  const kept = old ? removeTriggerWords(text, old.words) : text;
  return next ? addTriggerWords(kept, next.words) : kept.trim();
};

/** LoRAs that draw the same character: they share three or more of its looks. */
export const sameCharacter = (looks: Record<string, string[]>): string[] => {
  const names = Object.keys(looks);
  const group = new Set<string>();
  names.forEach((one, i) =>
    names.slice(i + 1).forEach((two) => {
      if (looks[one].filter((tag) => looks[two].includes(tag)).length >= 3) {
        group.add(one);
        group.add(two);
      }
    }),
  );
  return names.filter((name) => group.has(name));
};
