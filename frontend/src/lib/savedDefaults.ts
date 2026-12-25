import type { WorkspaceDraft } from "./workspaceCapabilities.ts";

const HIRES = [
  "hiresEnabled",
  "faceDetail",
  "hiresScale",
  "hiresUpscaler",
  "hiresSteps",
  "hiresDenoise",
] as const satisfies readonly (keyof WorkspaceDraft)[];

/** The LoRAs and Hires Fix as Save current defaults keeps them. A character's own text is a
 * prompt, and prompts are never saved. They have names of their own: under the job's names
 * (hires_enabled) every Chat and API picture would be enlarged too. */
export function savedExtras(draft: WorkspaceDraft): Record<string, unknown> {
  return {
    lora_selection: draft.selectedLoras.map(({ name, strength, place, own_clothes }) => ({
      name,
      strength,
      ...(place ? { place } : {}),
      ...(own_clothes ? { own_clothes } : {}),
    })),
    image_hires_choice: Object.fromEntries(HIRES.map((key) => [key, draft[key]])),
  };
}

/** The part of a draft those saved values set; values of another type are left out. */
export function restoredExtras(
  saved: Record<string, unknown>,
  current: WorkspaceDraft,
): Partial<WorkspaceDraft> {
  const patch: Record<string, unknown> = {};
  if (Array.isArray(saved.lora_selection)) {
    patch.selectedLoras = saved.lora_selection
      .filter((lora) => lora && typeof lora.name === "string" && Number.isFinite(lora.strength))
      .map(({ name, strength, place, own_clothes }) => ({
        name,
        strength,
        ...(["left", "middle", "right"].includes(place) ? { place } : {}),
        ...(own_clothes === true ? { own_clothes } : {}),
      }));
  }
  const hires = saved.image_hires_choice;
  if (hires && typeof hires === "object") {
    for (const key of HIRES) {
      const value = (hires as Record<string, unknown>)[key];
      if (typeof value === typeof current[key]) patch[key] = value;
    }
  }
  return patch as Partial<WorkspaceDraft>;
}
