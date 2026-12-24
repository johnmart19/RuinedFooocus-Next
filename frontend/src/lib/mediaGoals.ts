/** What a user wants to do with a sound, a video or a 3D model, and which of the Editor's
 * workflows do it. The page asks for the goal first and then offers only those models. */
export interface GoalRow {
  template: string;
  title: string;
  tasks: string[];
  makes?: string;
  prompt?: boolean;
  installed?: boolean;
}

export interface MediaGoal {
  id: string;
  label: string;
  /** No model for it is installed. */
  missing: boolean;
}

/** Goals in the order they are offered. audio.cpp lists only installed models, so the
 * goals it could do are offered without one too. */
const GOALS: Record<string, Array<{ id: string; label: string; audioCpp?: true }>> = {
  audio: [
    { id: "listen", label: "Write down what is said", audioCpp: true },
    { id: "who", label: "Find who speaks and when", audioCpp: true },
    { id: "clean", label: "Separate or clean the sound", audioCpp: true },
    { id: "voice", label: "Change the voice", audioCpp: true },
    { id: "song", label: "Change or cover a song" },
    { id: "midi", label: "Turn it into notes (MIDI)", audioCpp: true },
    { id: "talk", label: "Make a picture talk or sing" },
    { id: "dance", label: "Make someone dance to it" },
    { id: "timing", label: "Time a text to the recording", audioCpp: true },
    { id: "speech", label: "Find where someone speaks" },
    { id: "other", label: "Other tools" },
  ],
  video: [
    { id: "sharper", label: "Make it larger and sharper" },
    { id: "smooth", label: "Make it smoother" },
    { id: "change", label: "Change something in it" },
    { id: "remove", label: "Remove or replace a part" },
    { id: "extend", label: "Show more around it" },
    { id: "person", label: "Swap the person" },
    { id: "motion", label: "Move a picture like this" },
    { id: "restage", label: "Make a new video like this" },
    { id: "maps", label: "Get depth, pose or a cut-out" },
    { id: "listen", label: "Write down what is said" },
    { id: "who", label: "Find who speaks and when" },
    { id: "speech", label: "Find where someone speaks" },
    { id: "other", label: "Other tools" },
  ],
};

/** The goals a workflow serves, the main one first, from the tasks ComfyUI and audio.cpp name for it. One with
 * tasks RF does not know stays reachable under "Other tools". */
export function goalsOf(row: GoalRow, kind: string): string[] {
  const main = mainGoal(row, kind);
  // A transcript with speakers also answers who speaks when.
  return main === "listen" && /diari[sz]/i.test(row.title) ? [main, "who"] : [main];
}

export const goalOf = (row: GoalRow, kind: string): string => goalsOf(row, kind)[0];

function mainGoal(row: GoalRow, kind: string): string {
  const does = (...tasks: string[]) => tasks.some((task) => row.tasks.includes(task));
  // A 3D tool does one thing: it is its own goal.
  if (kind === "3d") return does("3D Texturing") ? "texture" : row.template;
  if (does("Speech Recognition")) return "listen";
  if (does("Transcript Alignment")) return "timing";
  if (does("Speaker Diarization")) return "who";
  if (does("Voice Activity")) return "speech";
  if (kind === "audio") {
    if (row.makes === "video") return /danc/i.test(row.title) ? "dance" : "talk";
    if (does("Audio to MIDI")) return "midi";
    if (does("Audio Separation", "Audio Enhancement", "Extract a Sound")) return "clean";
    if (does("Voice Conversion", "Singing Voice Conversion", "Voice Cloning")) return "voice";
    if (does("Audio Editing", "Music Cover")) return "song";
    return "other";
  }
  if (does("Video Upscale")) return "sharper";
  if (does("Frame Interpolation")) return "smooth";
  if (does("Character Replacement")) return "person";
  if (does("Motion Control")) return "motion";
  if (does("Inpainting")) return "remove";
  if (does("Outpainting")) return "extend";
  if (does("Pose Map", "Element Segmentation", "3D") || (does("ControlNet") && !row.prompt))
    return "maps";
  if (does("Video Edit")) return "change";
  if (does("ControlNet", "Video to Video")) return "restage";
  return "other";
}

/** The goals to offer for these workflows. */
export function mediaGoals(rows: GoalRow[], kind: string): MediaGoal[] {
  const missing = (id: string) =>
    !rows.some((row) => row.installed && goalsOf(row, kind).includes(id));
  if (kind === "3d") {
    const goals = rows.map((row) => {
      const id = goalOf(row, kind);
      return { id, label: id === "texture" ? "Paint a new texture" : modelName(row.title) };
    });
    return goals
      .filter((goal, index) => goals.findIndex((other) => other.id === goal.id) === index)
      .map((goal) => ({ ...goal, missing: missing(goal.id) }));
  }
  return (GOALS[kind] ?? [])
    .filter((goal) => goal.audioCpp || rows.some((row) => goalsOf(row, kind).includes(goal.id)))
    .map(({ id, label }) => ({ id, label, missing: missing(id) }));
}

/** A model's name without its engine and file format. */
export const modelName = (title: string): string =>
  title.replace(/ (· (audio\.cpp|Sculta)|\(audio\.cpp\))$/, "").replace(/ GGUF\b/, "");
