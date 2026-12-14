import type { BootstrapPayload, GenerationJob } from "../api/types.ts";
import {
  classifyCheckpoint,
  type AudioEngine,
  type WorkspaceId,
  type WorkspaceTask,
} from "./workspaceCapabilities.ts";

type Bootstrap = Pick<BootstrapPayload, "checkpoints"> | null | undefined;

/** Where a job belongs: its workspace, audio engine and task (Generate for
 * Create's and API clients' jobs, Process for the Editor's). */
export interface JobPlace {
  workspace: WorkspaceId;
  audioEngine?: AudioEngine;
  task: WorkspaceTask;
}

export function jobPlaceOf(job: GenerationJob, bootstrap: Bootstrap): JobPlace | null {
  if (!job.checkpoint) return null;
  const { workspace, audioEngine } = classifyCheckpoint(job.checkpoint, bootstrap);
  return { workspace, audioEngine, task: job.origin === "editor" ? "process" : "generate" };
}

/** A Create page's key: the workspace, and for Audio the engine too. */
export function placeKey(workspace: WorkspaceId, audioEngine: AudioEngine): string {
  return workspace === "audio" ? `audio:${audioEngine}` : workspace;
}

/** The Create page a job is shown on, or null for the Editor's and API jobs. */
export function jobPlace(job: GenerationJob, bootstrap: Bootstrap): string | null {
  if (job.origin !== "create") return null;
  const place = jobPlaceOf(job, bootstrap);
  return place ? placeKey(place.workspace, place.audioEngine ?? "comfyui") : null;
}
