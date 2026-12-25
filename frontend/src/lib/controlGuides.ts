import type { ModelConfigPayload } from "../api/types.ts";

/** What a model can take from the input picture instead of the picture itself. */
export type GuideKind = "canny" | "depth" | "sketch" | "recolour" | "control" | "alimama";

interface Guide {
  kind: GuideKind;
  label: string;
  /** The server's preset for it (powerup.default). */
  preset: string;
}

const CONTROL = "ControlNet / T2I adapter";
const ALIMAMA = "alimama-inpaint";

export const GUIDES: Guide[] = [
  { kind: "canny", label: "Its outlines (Canny)", preset: "Canny (high)" },
  { kind: "depth", label: "Its depth", preset: "Depth (high)" },
  { kind: "sketch", label: "It is a sketch to follow", preset: "Sketch" },
  { kind: "recolour", label: "Its light and dark, with new colors", preset: "Recolour" },
  { kind: "control", label: "It is a ready-made guide, such as a pose", preset: CONTROL },
  { kind: "alimama", label: "Change a part or extend it (AliMama)", preset: CONTROL },
];

type Choice = { cnSelection: string; controlRecipe: string };
type Config = Pick<
  ModelConfigPayload,
  "control_guides" | "controlnet_preset_types" | "control_recipes" | "controlnet_models"
> | null;

/** The guide the draft asks for, when the chosen model has it. */
export function chosenGuide(draft: Choice, config: Config): GuideKind | null {
  const type = config?.controlnet_preset_types?.[draft.cnSelection];
  const kind = type === "control" && draft.controlRecipe === ALIMAMA ? "alimama" : type;
  return kind && config?.control_guides?.[kind as GuideKind] ? (kind as GuideKind) : null;
}

/** The guide a run uses: it needs the input picture, except AliMama, which has its own. */
export function activeGuide(
  draft: Choice & { img2imgPath: string },
  config: Config,
): { kind: GuideKind; own: boolean; union: boolean; needsModel: boolean } | null {
  const kind = chosenGuide(draft, config);
  if (!kind || (!draft.img2imgPath && kind !== "alimama")) return null;
  const own = config?.control_guides?.[kind] === "own";
  const union =
    !own &&
    kind !== "alimama" &&
    draft.controlRecipe === "union" &&
    Boolean(config?.control_recipes?.includes("union"));
  // Only SDXL's four kinds have a ControlNet of RF's own choice.
  const automatic = Boolean(config?.control_guides?.recolour) && kind !== "control" && !union;
  return { kind, own, union, needsModel: !own && !automatic };
}

/** The draft's fields for a guide ("" is the picture itself). */
export function pickGuide(kind: string, draft: Choice): Choice {
  const guide = GUIDES.find((item) => item.kind === kind);
  return {
    cnSelection: guide?.preset ?? "None",
    controlRecipe:
      kind === "alimama"
        ? ALIMAMA
        : draft.controlRecipe === ALIMAMA
          ? "ordinary"
          : draft.controlRecipe,
  };
}

/** A ControlNet chosen for another model family is no longer in the list and is not sent. */
export const listedControlModel = (name: string, config: Config): string =>
  config?.controlnet_models?.includes(name) ? name : "";
