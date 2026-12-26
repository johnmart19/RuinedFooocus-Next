/** The Editor's simple start: what the user wants, and what the Editor sets up for it. */
export type EditTaskId =
  "part" | "whole" | "redraw" | "remove" | "extend" | "enlarge" | "cutout" | "figurine";

export interface EditTask {
  id: EditTaskId;
  /** The Editor action behind it. */
  action: "inpaint" | "edit" | "outpaint" | "upscale" | "rembg";
  label: string;
  hint: string;
  /** The name of the prompt field. */
  say?: string;
  /** The prompt field's example; without one the task needs no words. */
  example?: string;
  /** Which suggested model it starts with; null: it uses no image model. */
  model: "quick" | "best" | null;
  /** The words may stay empty: the request is then this. */
  request?: string;
}

export const EDIT_TASKS: EditTask[] = [
  {
    id: "part",
    action: "inpaint",
    label: "Change a part",
    hint: "Text, a color, an object. Paint over it, then say what it should be. Nothing else changes.",
    say: "Say what it should be",
    example: 'For example: Change "CAMERA" to "PHOTOS"',
    model: "quick",
  },
  {
    id: "whole",
    action: "edit",
    label: "Change the whole picture",
    hint: "Light, weather, style or clothes. What you don't mention stays.",
    say: "Say what to change",
    example: "For example: Make it evening, with warm light",
    model: "quick",
  },
  {
    id: "remove",
    action: "inpaint",
    label: "Remove something",
    hint: "Paint over it and name it. The background closes the gap.",
    say: "Say what to remove",
    example: "What should go? For example: the lamp",
    model: "quick",
  },
  {
    id: "redraw",
    action: "edit",
    label: "Make it sharp",
    hint: "Draws a blurry or small picture again, large and with fine detail.",
    say: "Add details (optional)",
    example: "Optional: what must stay as it is, and any text in the picture",
    model: "best",
    request:
      "Restore this picture as a sharp, highly detailed image. Keep the same subjects, composition, colors and text.",
  },
  {
    id: "extend",
    action: "outpaint",
    label: "Add space around",
    hint: "Continues the picture beyond its edges, for example when something is cut off.",
    say: "Add details (optional)",
    example: "Optional: what the new space shows",
    model: "quick",
  },
  {
    id: "enlarge",
    action: "upscale",
    label: "Enlarge",
    hint: "The same picture with more pixels, in seconds.",
    model: null,
  },
  {
    id: "cutout",
    action: "rembg",
    label: "Cut out the subject",
    hint: "Keeps what stands out most and makes the rest transparent. Paint over something to keep only that.",
    model: null,
  },
  {
    id: "figurine",
    action: "edit",
    label: "Turn into a figurine",
    hint: "Draws a character again as a collectible 3D figure, with the same face, clothes and pose.",
    say: "Add details (optional)",
    example: "Optional: where it stands, for example: on a forest path in autumn, warm light",
    model: "quick",
    request:
      "Turn this picture into a high-quality 3D render of the same character as a premium collectible PVC figurine. " +
      "Keep the complete outfit with every single part exactly as drawn, the hairstyle, the pose, the proportions and the framing. " +
      "Keep the exact outline of the face and chin and the exact shape and place of the eyes, eyelids and brows: do not make the face rounder or younger. " +
      "Keep every color of the picture exactly, just as bright and saturated: the eyes, hair, clothes, gloves, glowing parts, light and surroundings. " +
      "Each part is made of what it shows: cloth stays thin cloth with fine folds, skin is soft and matte, metal is metal, glass is clear, fire and liquid glow. " +
      "Smooth clean surfaces with soft shading and real depth, no black outlines, no ink lines. " +
      "Keep the surroundings in their colors as a gently blurred 3D scene in the same style, unless told otherwise.",
  },
];

/** The task the Editor is set to: only while its action still is the task's. */
export const activeTask = (id: string | null | undefined, action: string): EditTask | null =>
  EDIT_TASKS.find((task) => task.id === id && task.action === action) ?? null;

/** What is sent for the user's words. */
export function taskPrompt(task: EditTask | null, words: string, example = false): string {
  const text = words.trim();
  if (example && takesExample(task) && text) {
    return `${text.replace(/[.\s]+$/, "")}. It must look exactly like the one in the second picture: the same shape, parts, colors and lettering.`;
  }
  if (task?.id === "remove" && text) {
    // "Remove the bicycle" and "fill its place" left it standing; this took it away 6 of 6.
    const what = text.replace(/[.\s]+$/, "");
    return `Remove ${what} completely, with its shadow. The place where it was shows only the background, which goes on behind it.`;
  }
  if (task?.request) return text ? `${task.request} ${text}` : task.request;
  return words;
}

export type SpaceSide = "top" | "bottom" | "left" | "right";
const SPACE_AMOUNTS = { little: 0.1, more: 0.25, lot: 0.5 } as const;
export type SpaceAmount = keyof typeof SPACE_AMOUNTS;

/** "Add space around" in words: the chosen sides grow by a part of the picture. */
export function spaceMargins(
  sides: readonly SpaceSide[],
  amount: SpaceAmount,
  width: number,
  height: number,
) {
  const margin = (side: SpaceSide, length: number) =>
    sides.includes(side)
      ? Math.min(1024, Math.max(64, Math.round((length * SPACE_AMOUNTS[amount]) / 8) * 8))
      : 0;
  return {
    top: margin("top", height),
    bottom: margin("bottom", height),
    left: margin("left", width),
    right: margin("right", width),
    feather: 16,
  };
}

/** With an example picture the bare "the one in the second picture" kept the old thing: the
 * new one has to be described. */
export const EXAMPLE_WORDS =
  "For example: Replace the phone with the black phone from the second picture, seen from the back";

/** Whether a second picture can show how the new thing must look (this phone, this person). */
export const takesExample = (task: EditTask | null): boolean =>
  task?.id === "part" || task?.id === "whole";

/** Why the task can't start yet, or null. */
export function taskProblem(task: EditTask | null, words: string, mask: string | null) {
  if (!task) return null;
  if (task.action === "inpaint" && !mask) return "Paint over the place in the picture first.";
  if (task.action === "inpaint" && !words.trim()) {
    return task.id === "remove" ? "Say what to remove." : "Say what the painted place should be.";
  }
  if (task.id === "whole" && !words.trim()) return "Say what to change.";
  return null;
}

/** A word, a text or one thing's color is hard to find in a whole picture: the model often
 * changes the wrong place, and a painted one never. */
export const betterPainted = (task: EditTask | null, words: string): boolean =>
  task?.id === "whole" &&
  /["“”„«»].+?["“”«»]|\b(words?|text|letters?|title|heading|label|logo|date|button|icon)\b|(?:слов|текст|надпис|букв|заголов|логотип|дат[ауы]|значок|кнопк|напис|літер)/i.test(
    words,
  );
