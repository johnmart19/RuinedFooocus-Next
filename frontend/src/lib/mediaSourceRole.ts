const VOICE_TASKS = new Set(["Voice Cloning", "Voice Conversion", "Singing Voice Conversion"]);
const LISTEN_TASKS = new Set([
  "Speech Recognition",
  "Speaker Diarization",
  "Voice Activity",
  "Transcript Alignment",
]);

/** The tool an Editor page opens on: an installed one that makes what the page is about
 * (a video tool for videos), then one that reads speech, before one that needs downloads. */
export function firstMediaWorkflow<
  T extends { tasks: string[]; makes?: string; installed?: boolean },
>(workflows: T[], kind: string): T | undefined {
  const ready = workflows.filter((row) => row.installed);
  return (
    ready.find((row) => row.makes === kind) ??
    ready.find((row) => row.tasks.includes("Speech Recognition")) ??
    ready[0] ??
    workflows[0]
  );
}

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
