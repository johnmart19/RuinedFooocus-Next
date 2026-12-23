import type { WorkspaceDraft } from "@/lib/workspaceCapabilities";

/** The style that puts the chosen LoRAs' trigger words into the prompt. */
export const LORA_KEYWORDS = "LoRA keywords";

/** The draft with these LoRAs. The first one turns the automatic words on, removing the
 * last one turns them off; between those the checkbox decides. */
export const withLoras = (d: WorkspaceDraft, selectedLoras: WorkspaceDraft["selectedLoras"]) => {
  const others = d.selectedStyles.filter((name) => name !== LORA_KEYWORDS);
  const selectedStyles = !selectedLoras.length
    ? others
    : d.selectedLoras.length
      ? d.selectedStyles
      : [...others, LORA_KEYWORDS];
  return { ...d, selectedLoras, selectedStyles };
};

const BASE: Record<string, string> = {
  pony: "sdxl",
  illustrious: "sdxl",
  noobai: "sdxl",
  "sdxl 1.0": "sdxl",
};

/** A family as LoRAs and models share it ("Krea 2" and "Krea2"; Pony runs on SDXL). */
export function baseFamily(family: string | null | undefined): string {
  const name = (family ?? "").toLowerCase();
  return BASE[name] ?? name.replace(/[^a-z0-9]/g, "");
}
