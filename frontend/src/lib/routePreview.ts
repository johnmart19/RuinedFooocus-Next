import { apiFetch } from "../api/client.ts";
import type { ModelConfigPayload } from "../api/types.ts";
import { buildGenerationPayload } from "./requestBuilder.ts";
import {
  deriveCapabilities,
  type AudioEngine,
  type RoutePreview,
  type WorkspaceDraft,
  type WorkspaceId,
} from "./workspaceCapabilities.ts";

/** The parts of a job that decide which workflow Automatic runs; "" when
 * there is nothing to decide (a workflow is picked, or the model's settings
 * all belong to one workflow). Text, seed and option values do not matter. */
export function routeRequestKey(
  draft: WorkspaceDraft,
  config: ModelConfigPayload | null,
  workspace: WorkspaceId,
  audioEngine: AudioEngine,
): string {
  if (!config || !draft.checkpoint || draft.selectedWorkflow) return "";
  if (config.checkpoint !== draft.checkpoint) return "";
  if ((config.templates?.modes?.length || 0) < 2 && (config.media?.ways?.length || 0) < 2)
    return "";
  const caps = deriveCapabilities(config, workspace, audioEngine, draft.checkpoint);
  if (
    (caps.requiresMediaImage && !draft.startImage) ||
    (caps.requiresMediaVideo && !draft.inputVideo) ||
    (caps.requiresMediaAudio && !draft.inputAudio)
  )
    return "";
  if (
    (config.media?.ways?.length || 0) > 0 &&
    !draft.startImage &&
    !draft.inputVideo &&
    !draft.inputAudio &&
    !draft.prompt.trim()
  )
    return "";
  const payload = { ...buildGenerationPayload(draft, caps, config) };
  for (const key of [
    "prompt",
    "negative_prompt",
    "seed",
    "random_seed",
    "image_number",
    "styles",
    "comfy_template_options",
    "steps",
    "cfg",
    "sampler_name",
    "scheduler",
  ]) {
    delete payload[key];
  }
  // A sampling edit also refreshes the routed rows, including per-row reset.
  return JSON.stringify([payload, config.sampling?.rows?.map((row) => row.value)]);
}

/** POST /generation/route: the workflow the job would run, by the server's rules. */
export function fetchRoute(
  draft: WorkspaceDraft,
  config: ModelConfigPayload,
  workspace: WorkspaceId,
  audioEngine: AudioEngine,
): Promise<RoutePreview> {
  const caps = deriveCapabilities(config, workspace, audioEngine, draft.checkpoint);
  return apiFetch<RoutePreview>("/api/v1/generation/route", {
    method: "POST",
    body: JSON.stringify(buildGenerationPayload(draft, caps, config)),
  });
}
