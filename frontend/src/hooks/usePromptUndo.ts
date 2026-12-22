import { useState } from "react";

export interface PromptPair {
  prompt: string;
  negativePrompt: string;
  selectedStyles: string[];
}

/** The prompts before a tool (a rewrite, baked styles, a described picture, a preset)
 * replaced them. Typing is not a replacement and ends the offer to undo. */
export const usePromptUndo = (draft: PromptPair, scope: string) => {
  const { prompt, negativePrompt, selectedStyles } = draft;
  const [seen, setSeen] = useState({ scope, prompt, negativePrompt, selectedStyles });
  const [before, setBefore] = useState<PromptPair | null>(null);

  if (seen.scope !== scope) {
    setSeen({ scope, prompt, negativePrompt, selectedStyles });
    setBefore(null);
  } else if (seen.prompt !== prompt || seen.negativePrompt !== negativePrompt) {
    setSeen({ scope, prompt, negativePrompt, selectedStyles });
    // Undoing, typing and filling an empty box leave nothing worth bringing back.
    const undone = before?.prompt === prompt && before.negativePrompt === negativePrompt;
    const empty = !seen.prompt.trim() && !seen.negativePrompt.trim();
    setBefore(
      undone || empty
        ? null
        : {
            prompt: seen.prompt,
            negativePrompt: seen.negativePrompt,
            selectedStyles: seen.selectedStyles,
          },
    );
  } else if (seen.selectedStyles !== selectedStyles) {
    // Baking styles into the prompt also clears them, so undoing brings them back.
    setSeen({ ...seen, selectedStyles });
  }
  return {
    before,
    /** What the user types is known here before the draft changes, so it is no replacement. */
    typed: (change: Partial<PromptPair>) => {
      setSeen({ scope, prompt, negativePrompt, selectedStyles, ...change });
      setBefore(null);
    },
  };
};
