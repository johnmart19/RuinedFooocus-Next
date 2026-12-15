const VOICE_TASKS = new Set(["Voice Cloning", "Voice Conversion", "Singing Voice Conversion"]);
const LISTEN_TASKS = new Set([
  "Speech Recognition",
  "Speaker Diarization",
  "Voice Activity Detection",
  "Forced Alignment",
]);

/** The source drop zone's label and hint for a workflow's tasks. */
export function sourceRoleFor(tasks: string[]): { label: string; hint?: string } {
  if (tasks.some((task) => VOICE_TASKS.has(task)))
    return {
      label: "Voice to clone",
      hint: "A short, clean recording of the voice (about 5 to 30 seconds). Type what it says under Reference text, if the workflow asks for it.",
    };
  if (tasks.some((task) => LISTEN_TASKS.has(task))) return { label: "Recording to analyse" };
  return { label: "Select or drop source media" };
}
