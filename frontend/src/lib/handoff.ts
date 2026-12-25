import { classifyCheckpoint } from "@/lib/workspaceCapabilities";
import { apiFetch } from "@/api/client";
import type { GalleryItem, InstalledModelItem } from "@/api/types";
import { STARTING_STRENGTH } from "@/components/workspace/ChosenLoras";
import { baseFamily, withLoras } from "@/lib/draftLoras";
import { imageInputModels, type HandoffFile } from "@/lib/handoffRules";
import type { WorkspaceDraft } from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";
import { useWorkspaceStore } from "@/stores/useWorkspaceStore";

/** Which handoffs can work now: a picture → 3D or Video needs an installed model
 * that takes a picture. */
export function useHandoffTargets() {
  const bootstrap = useAppStore((s) => s.bootstrap);
  // Guests have the Images page only.
  const guest = Boolean(bootstrap?.health?.guest);
  return {
    make3d: !guest && imageInputModels(bootstrap, "3d").length > 0,
    animate: !guest && imageInputModels(bootstrap, "video").length > 0,
  };
}

/** Open 3D or Video → Generate with this picture as the input (start) image. The
 * workspace keeps its model when that model takes a picture; otherwise the first
 * installed model that does is picked. */
export function sendImageTo(workspace: "3d" | "video", image: HandoffFile) {
  const app = useAppStore.getState();
  const store = useWorkspaceStore.getState();
  const models = imageInputModels(app.bootstrap, workspace);
  const current = store.drafts[workspace].checkpoint;
  const patch: Partial<WorkspaceDraft> = {
    startImage: { path: image.path, url: image.url || image.path },
    endImage: null,
  };
  if (models.length && !models.some((m) => m.value === current)) {
    Object.assign(patch, {
      checkpoint: models[0].value,
      selectedWorkflow: "",
      templateValues: {},
      inputVideo: null,
      inputAudio: null,
    } satisfies Partial<WorkspaceDraft>);
  }
  store.updateDraft(workspace, patch);
  store.setWorkspaceTask(workspace, "generate");
  app.setTab(workspace);
}

const PAGES = { image: "images", video: "video", "3d": "3d" } as const;

/** Whether Models can hand this model or LoRA to the page that uses it. */
export function canUseModel(model: InstalledModelItem, media: string): boolean {
  if (model.kind === "loras") return media === "images";
  const known = useAppStore.getState().bootstrap?.checkpoints || [];
  return (
    model.kind === "checkpoints" &&
    known.some((c) => c.value === model.name && !c.edit_only && c.kind! in PAGES)
  );
}

/** Open Generate with this model, or with this LoRA on a model it fits. */
export function createWithModel(model: InstalledModelItem, installed: InstalledModelItem[]) {
  const app = useAppStore.getState();
  const store = useWorkspaceStore.getState();
  const known = app.bootstrap?.checkpoints || [];
  let page: "images" | "video" | "3d" = "images";
  const take = (checkpoint: string) =>
    store.updateDraft(page, { checkpoint, selectedWorkflow: "" });
  if (model.kind === "loras") {
    const fits = (name: string) =>
      installed.some(
        (m) =>
          m.kind === "checkpoints" &&
          m.name === name &&
          baseFamily(m.family) === baseFamily(model.family),
      );
    if (model.family && !fits(store.drafts.images.checkpoint)) {
      const other = known.find((c) => c.kind === "image" && !c.edit_only && fits(c.value));
      if (other) {
        take(other.value);
        // LoRAs of the model before don't fit this one.
        store.updateDraft("images", (draft) => withLoras(draft, []));
      }
    }
    store.updateDraft("images", (draft) =>
      draft.selectedLoras.some((lora) => lora.name === model.name)
        ? draft
        : withLoras(draft, [
            ...draft.selectedLoras,
            { name: model.name, strength: STARTING_STRENGTH, starting: true },
          ]),
    );
  } else {
    const entry = known.find((c) => c.value === model.name);
    page = PAGES[(entry?.kind ?? "image") as keyof typeof PAGES] ?? "images";
    take(model.name);
  }
  store.setWorkspaceTask(page, "generate");
  app.setTab(page);
}

/** An installed audio.cpp package: Generate with it, or Edit when it works on a recording. */
export function openAudioCpp(packageId: string) {
  const app = useAppStore.getState();
  const store = useWorkspaceStore.getState();
  const own = `audiocpp:${packageId}`;
  const model = app.bootstrap?.checkpoints?.find(
    (c) => c.value === own || c.value.startsWith(`${own}@`),
  );
  if (model) {
    store.setAudioEngine(classifyCheckpoint(model.value, app.bootstrap).audioEngine ?? "audiocpp");
    store.updateDraft("audio", { checkpoint: model.value, selectedWorkflow: "" });
  } else store.setWantedAudio(`${own}@`);
  store.setWorkspaceTask("audio", model ? "generate" : "process");
  app.setTab("audio");
}

/** Open 3D → Edit with this mesh, a texturing workflow selected. */
export function textureMesh(mesh: HandoffFile) {
  const store = useWorkspaceStore.getState();
  store.setMediaSource("3d", {
    kind: "3d",
    path: mesh.path,
    url: mesh.url || mesh.path,
    filename: mesh.filename || mesh.path.split(/[\\/]/).pop() || mesh.path,
    intent: "texture",
  });
  store.setWorkspaceTask("3d", "process");
  useAppStore.getState().setTab("3d");
}

/** Whether a video has a soundtrack (it can be saved as an audio format). */
export async function hasSoundtrack(path: string): Promise<boolean> {
  try {
    const res = await apiFetch<{ formats: string[] }>(
      `/api/v1/media/convert-formats?path=${encodeURIComponent(path)}`,
    );
    return (res.formats || []).includes("wav");
  } catch {
    return false;
  }
}

/** Extract a video's soundtrack (WAV, what Audio → Edit reads without another
 * decode) and open it in Audio → Edit. */
export async function soundtrackToAudio(video: HandoffFile) {
  const out = await apiFetch<{ path: string; url: string; filename: string }>(
    "/api/v1/media/extract-audio",
    { method: "POST", body: JSON.stringify({ path: video.path, format: "wav" }) },
  );
  const store = useWorkspaceStore.getState();
  store.setMediaSource("audio", { kind: "audio", ...out });
  store.setWorkspaceTask("audio", "process");
  useAppStore.getState().setTab("audio");
}

export type GalleryKind = "image" | "video" | "audio" | "3d";

/** The Gallery's name for files of a kind to work on: "audio" there has MIDI notes too. */
export const sourceKind = (kind: GalleryKind): string => (kind === "audio" ? "recording" : kind);

/** The newest Gallery file of a kind (an image, not a mesh, for a picture input). */
export async function latestGalleryItem(kind: GalleryKind): Promise<GalleryItem | null> {
  try {
    const res = await apiFetch<{ items: GalleryItem[] }>(
      `/api/v1/gallery?page_size=1&kind=${sourceKind(kind)}`,
    );
    return res.items?.[0] ?? null;
  } catch {
    return null;
  }
}

export {
  handoffKind,
  pathFromMediaUrl,
  textureWorkflow,
  type HandoffFile,
} from "@/lib/handoffRules";
