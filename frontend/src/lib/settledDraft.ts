import type { ModelConfigPayload } from "../api/types.ts";
import { pendingWrites, writesSettled } from "./pendingWrites.ts";
import {
  configFitsDraft,
  deriveCapabilities,
  type DerivedCapabilities,
  type WorkspaceDraft,
  type WorkspaceId,
} from "./workspaceCapabilities.ts";

export interface DraftSnapshot {
  draft: WorkspaceDraft;
  config: ModelConfigPayload | null;
  audioEngine: "comfyui" | "audiocpp";
}

export interface SettledDraft {
  draft: WorkspaceDraft;
  config: ModelConfigPayload | null;
  caps: DerivedCapabilities;
}

/** Whether ``config`` is the one the draft's current pick shows: same model,
 * built for its workflow and for its sampling preset. */
export function configReady(config: ModelConfigPayload, draft: WorkspaceDraft): boolean {
  if (!configFitsDraft(config, draft)) return false;
  const presets = config.performance_choices || [];
  return presets.length === 0 || config.selected_performance === draft.performancePreset;
}

/**
 * The draft and config a run sends: read once every settings write and the
 * model config load for the current pick have landed. Null when the config for
 * the current pick never arrives (a failed load): a run never falls back to an
 * older config.
 */
export async function settledDraft(
  workspace: WorkspaceId,
  load: { current: Promise<void> | null },
  snapshot: () => DraftSnapshot,
  { attempts = 40, tick = 50 }: { attempts?: number; tick?: number } = {},
): Promise<SettledDraft | null> {
  for (let attempt = 0; attempt < attempts; attempt++) {
    await writesSettled();
    await load.current;
    const { draft, config, audioEngine } = snapshot();
    const ready = !draft.checkpoint || (config !== null && configReady(config, draft));
    if (ready && pendingWrites() === 0) {
      return {
        draft,
        config,
        caps: deriveCapabilities(config, workspace, audioEngine, draft.checkpoint),
      };
    }
    // The page has not started loading the new pick yet: give it a moment.
    await new Promise((resolve) => setTimeout(resolve, tick));
  }
  return null;
}
