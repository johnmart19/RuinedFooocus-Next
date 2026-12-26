import type { ChoiceOption } from "@/api/types";
import { modelName } from "./modelName.ts";

export type JobKind = "image" | "video" | "music" | "speech" | "3d";

/** A model file as a person reads it: the name the pages list it under, else its file name
 * without folder and ending. */
export function modelLabel(model: unknown, listed: readonly ChoiceOption[] = []): string {
  const value = String(model ?? "");
  const entry = listed.find((item) => item.value === value);
  if (entry) return entry.label.replace(/ \((?:not installed|audio\.cpp)\)/g, "");
  return (modelName(value).split(/[\\/]/).pop() ?? "").replace(
    /\.(safetensors|gguf|ckpt|pt|pth|sft)$/i,
    "",
  );
}

/** What a job makes, for its icon. */
export function jobKind(model: string, listed: readonly ChoiceOption[] = []): JobKind {
  if (model.startsWith("mesh:")) return "3d";
  const entry = listed.find((item) => item.value === model);
  if (model.startsWith("audiocpp:")) return entry?.task === "music" ? "music" : "speech";
  if (entry?.kind === "audio") return "music";
  return entry?.kind === "video" || entry?.kind === "3d" ? entry.kind : "image";
}
