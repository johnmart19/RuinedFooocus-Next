import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import type { ModelConfigPayload } from "@/api/types";
import { DEFAULT_CONTROL_OPTIONS } from "@/components/create/controlOptionsState";
import { restoredExtras } from "@/lib/savedDefaults";
import { DEFAULT_SCHEDULED_LORA } from "@/components/create/scheduledLoraState";
import {
  createDefaultDraft,
  reconcileDraftOnModelChange,
  type AudioEngine,
  type WorkspaceDraft,
  type WorkspaceId,
  type WorkspaceTask,
} from "@/lib/workspaceCapabilities";

export type DraftBucket = "images" | "video" | "3d" | "audioComfy" | "audioCpp";

interface PendingMediaSource {
  kind: "video" | "audio" | "3d";
  path: string;
  url: string;
  filename: string;
  /** What a handoff opened it for: "texture" selects a texturing workflow. */
  intent?: "texture";
}

export function bucketForWorkspace(workspace: WorkspaceId, audioEngine: AudioEngine): DraftBucket {
  if (workspace === "audio") {
    return audioEngine === "audiocpp" ? "audioCpp" : "audioComfy";
  }
  return workspace;
}

interface WorkspaceState {
  drafts: Record<DraftBucket, WorkspaceDraft>;
  audioEngine: AudioEngine;
  activeWorkspaceTask: Record<WorkspaceId, WorkspaceTask>;
  modelConfigs: Record<string, ModelConfigPayload>;
  resetNotices: Record<WorkspaceId, string[]>;
  mediaSources: Record<"video" | "audio" | "3d", PendingMediaSource | null>;
  defaultsApplied: boolean;
  /** The start of the audio.cpp model id Audio → Edit opens with ("Use this model"). */
  wantedAudio: string;
  setWantedAudio: (template: string) => void;

  updateDraft: (
    workspace: WorkspaceId,
    patch: Partial<WorkspaceDraft> | ((prev: WorkspaceDraft) => WorkspaceDraft),
  ) => void;
  setAudioEngine: (engine: AudioEngine) => void;
  setWorkspaceTask: (workspace: WorkspaceId, task: WorkspaceTask) => void;
  applyModelConfig: (workspace: WorkspaceId, config: ModelConfigPayload) => void;
  resetSection: (workspace: WorkspaceId, section: string) => void;
  dismissNotices: (workspace: WorkspaceId) => void;
  setMediaSource: (kind: "video" | "audio" | "3d", source: PendingMediaSource | null) => void;
  initDefaults: (defaults: Record<string, unknown> | null | undefined) => void;
}

const makeInitialDrafts = (): Record<DraftBucket, WorkspaceDraft> => ({
  images: createDefaultDraft(),
  video: createDefaultDraft(),
  "3d": createDefaultDraft(),
  audioComfy: createDefaultDraft(),
  audioCpp: createDefaultDraft(),
});

/** What survives a reload: each workspace's draft, the audio engine, Generate
 * or Process, and the Editor's sources. Kept in sessionStorage: drafts hold
 * prompt text, which RuinedFooocus never stores beyond the session (only a
 * result's own metadata keeps its prompt), so they end when the window closes.
 * Model configs and notices are fetched again. */
// A build of 15 Dec 2026 kept drafts in localStorage (on disk, across restarts).
localStorage.removeItem("rf_workspace");

type SavedWorkspace = Pick<
  WorkspaceState,
  "drafts" | "audioEngine" | "activeWorkspaceTask" | "mediaSources" | "defaultsApplied"
>;

export const useWorkspaceStore = create<WorkspaceState>()(
  persist(
    (set) => ({
      drafts: makeInitialDrafts(),
      audioEngine: "comfyui",
      activeWorkspaceTask: {
        images: "generate",
        video: "generate",
        "3d": "generate",
        audio: "generate",
      },
      modelConfigs: {},
      resetNotices: {
        images: [],
        video: [],
        "3d": [],
        audio: [],
      },
      mediaSources: {
        video: null,
        audio: null,
        "3d": null,
      },
      defaultsApplied: false,
      wantedAudio: "",
      setWantedAudio: (wantedAudio) => set({ wantedAudio }),

      updateDraft: (workspace, patch) => {
        set((state) => {
          const bucket = bucketForWorkspace(workspace, state.audioEngine);
          const prev = state.drafts[bucket];
          const next = typeof patch === "function" ? patch(prev) : { ...prev, ...patch };
          return {
            drafts: {
              ...state.drafts,
              [bucket]: next,
            },
          };
        });
      },

      setAudioEngine: (engine) => set({ audioEngine: engine }),

      setWorkspaceTask: (workspace, task) =>
        set((state) => ({
          activeWorkspaceTask: {
            ...state.activeWorkspaceTask,
            [workspace]: task,
          },
        })),

      applyModelConfig: (workspace, config) =>
        set((state) => {
          const bucket = bucketForWorkspace(workspace, state.audioEngine);
          const prev = state.drafts[bucket];
          const { draft, notices } = reconcileDraftOnModelChange(prev, config);
          return {
            modelConfigs: {
              ...state.modelConfigs,
              [config.checkpoint]: config,
            },
            drafts: {
              ...state.drafts,
              [bucket]: draft,
            },
            resetNotices: {
              ...state.resetNotices,
              [workspace]: notices.length > 0 ? notices : state.resetNotices[workspace],
            },
          };
        }),

      resetSection: (workspace, section) =>
        set((state) => {
          const bucket = bucketForWorkspace(workspace, state.audioEngine);
          const prev = state.drafts[bucket];
          let patch: Partial<WorkspaceDraft> = {};
          if (section === "template") {
            patch = { templateValues: {} };
          } else if (section === "hires") {
            patch = {
              hiresEnabled: false,
              faceDetail: false,
              hiresScale: 1.5,
              hiresUpscaler: "Latent",
              hiresSteps: 20,
              hiresDenoise: 0.55,
            };
          } else if (section === "upscale") {
            patch = {
              upscaler: "Off",
              upscaleTarget: "Generated image",
              upscaleFactor: "any",
            };
          } else if (section === "conditioning") {
            patch = {
              img2imgPath: "",
              img2imgUrl: null,
              img2imgStrength: 0.5,
              cnSelection: "None",
              cnModel: "",
              cnStrength: 1.0,
              cnStart: 0.0,
              cnStop: 1.0,
              controlRecipe: "ordinary",
              controlOpts: DEFAULT_CONTROL_OPTIONS,
              imageResizeMode: "preserve",
              diffDiffusion: false,
            };
          } else if (section === "guidance") {
            patch = {
              cfgGuidanceMode: "Off",
              samplingShift: "",
              pagScale: "",
              freeuV2: false,
              vaeTiled: false,
              guidanceValues: {},
              lcmSampler: false,
            };
          } else if (section === "models") {
            patch = {
              selectedLoras: [],
              schedLora: DEFAULT_SCHEDULED_LORA,
              modelRecipePath: "",
              clipLayerSource: "request",
              refinerModel: "",
              refinerSwitch: 0.8,
              hypernetworkModel: "",
              hypernetworkStrength: 1.0,
            };
          } else if (section === "extras") {
            patch = {
              autoNegative: false,
              outputFormat: "png",
              outputBitDepth: "",
              outputColorSpace: "",
              outputCrf: 18,
            };
          }
          return {
            drafts: {
              ...state.drafts,
              [bucket]: { ...prev, ...patch },
            },
          };
        }),

      dismissNotices: (workspace) =>
        set((state) => ({
          resetNotices: {
            ...state.resetNotices,
            [workspace]: [],
          },
        })),

      setMediaSource: (kind, source) =>
        set((state) => ({
          mediaSources: { ...state.mediaSources, [kind]: source },
        })),

      initDefaults: (defaults) =>
        set((state) => {
          if (state.defaultsApplied || !defaults) return state;
          const defs = defaults;
          const basePatch: Partial<WorkspaceDraft> = {
            performancePreset:
              typeof defs.performance === "string" && defs.performance
                ? defs.performance
                : state.drafts.images.performancePreset,
            aspectRatio:
              typeof defs.aspect_ratios_selection === "string" && defs.aspect_ratios_selection
                ? defs.aspect_ratios_selection
                : state.drafts.images.aspectRatio,
            width:
              typeof defs.custom_width === "number" ? defs.custom_width : state.drafts.images.width,
            height:
              typeof defs.custom_height === "number"
                ? defs.custom_height
                : state.drafts.images.height,
            imageNumber:
              typeof defs.image_number === "number"
                ? defs.image_number
                : state.drafts.images.imageNumber,
            upscaler:
              typeof defs.automatic_upscale === "string"
                ? defs.automatic_upscale
                : state.drafts.images.upscaler,
            outputFormat:
              typeof defs.output_format === "string" && defs.output_format
                ? defs.output_format
                : state.drafts.images.outputFormat,
            outputBitDepth:
              typeof defs.output_bit_depth === "string"
                ? defs.output_bit_depth
                : state.drafts.images.outputBitDepth,
            outputColorSpace:
              typeof defs.output_color_space === "string"
                ? defs.output_color_space
                : state.drafts.images.outputColorSpace,
          };
          // Saved with "Use model recommended size" off; else the model's own size stays.
          if (defs.resolution_own === true && typeof defs.custom_width === "number")
            Object.assign(basePatch, { followSize: false, aspectRatio: "Custom..." });
          if (typeof defs.seed_random === "boolean") basePatch.randomSeed = defs.seed_random;
          if (typeof defs.seed === "number" && defs.seed >= 0) basePatch.seed = defs.seed;
          if (typeof defs.auto_negative_prompt === "boolean")
            basePatch.autoNegative = defs.auto_negative_prompt;
          if (Array.isArray(defs.style) && defs.style.length)
            basePatch.selectedStyles = defs.style.filter((name) => typeof name === "string");
          const loras = [1, 2, 3, 4, 5].flatMap((slot) => {
            const name = defs[`lora_${slot}_model`];
            const strength = Number(defs[`lora_${slot}_weight`]);
            return typeof name === "string" && name && name !== "None"
              ? [{ name, strength: Number.isFinite(strength) ? strength : 0.8 }]
              : [];
          });
          if (loras.length) basePatch.selectedLoras = loras;
          Object.assign(basePatch, restoredExtras(defs, state.drafts.images));
          return {
            defaultsApplied: true,
            drafts: {
              ...state.drafts,
              images: { ...state.drafts.images, ...basePatch },
            },
          };
        }),
    }),
    {
      name: "rf_workspace",
      version: 1,
      storage: createJSONStorage(() => sessionStorage),
      partialize: (state): SavedWorkspace => ({
        drafts: state.drafts,
        audioEngine: state.audioEngine,
        activeWorkspaceTask: state.activeWorkspaceTask,
        mediaSources: state.mediaSources,
        defaultsApplied: state.defaultsApplied,
      }),
      // Saved drafts over fresh ones: fields added since they were saved get
      // their defaults.
      merge: (saved, current) => {
        const restored = (saved ?? {}) as Partial<SavedWorkspace>;
        const drafts = { ...current.drafts };
        for (const bucket of Object.keys(drafts) as DraftBucket[]) {
          const draft = restored.drafts?.[bucket];
          if (draft) drafts[bucket] = { ...current.drafts[bucket], ...draft };
        }
        return {
          ...current,
          ...restored,
          drafts,
          activeWorkspaceTask: { ...current.activeWorkspaceTask, ...restored.activeWorkspaceTask },
          mediaSources: { ...current.mediaSources, ...restored.mediaSources },
        };
      },
    },
  ),
);
