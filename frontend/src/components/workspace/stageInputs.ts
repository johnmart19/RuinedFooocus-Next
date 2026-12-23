import type { MediaSettings } from "@/api/types";
import { inputFieldHint, type DerivedCapabilities } from "@/lib/workspaceCapabilities";

export type InputKind = "image" | "video" | "audio";

/** The files the empty stage asks for: what the model needs, and a video's or 3D model's
 * picture. Other optional files stay in the settings. */
export function stageInputs(
  caps: DerivedCapabilities,
  media: MediaSettings | null | undefined,
): InputKind[] {
  if (!media || caps.isAudioCpp) return [];
  const oneOf = (kind: InputKind) =>
    inputFieldHint(media, kind) === "One of the inputs this model needs.";
  const kinds: InputKind[] = [];
  if (caps.supportsMediaImage && (media.kind !== "audio" || caps.requiresMediaImage))
    kinds.push("image");
  if (caps.requiresMediaVideo || (caps.supportsMediaVideo && oneOf("video"))) kinds.push("video");
  if (caps.requiresMediaAudio || (caps.supportsMediaAudio && oneOf("audio"))) kinds.push("audio");
  return kinds;
}
