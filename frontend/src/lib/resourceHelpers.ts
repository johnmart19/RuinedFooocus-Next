export interface WildcardItem {
  path: string;
  name: string;
  token: string;
  label: string;
  group: string;
  count?: number;
  samples?: string[];
}

const WILDCARD_WORD_MAP: Record<string, string> = {
  cardname: "Card name",
  charactertype: "Character type",
  episodetitle: "Episode title",
  eyecolor: "Eye color",
  fashiondesigner: "Fashion designer",
  haircolor: "Hair color",
  hairstyle: "Hair style",
  poemline: "Poem line",
  songline: "Song line",
  celeb_name: "Celebrity name",
  element_types: "Element types",
};

const SDXL_FAMILY_TOKENS = new Set([
  "sdxl",
  "sdxl10",
  "sdxl09",
  "sdxlturbo",
  "sdxllightning",
  "sdxlhyper",
  "pony",
  "illustrious",
  "noobai",
]);

function normFamily(value: string | null | undefined): string {
  return String(value || "")
    .toLowerCase()
    .replace(/v?\d+(\.\d+)?/g, (m) => m.replace(/\./g, ""))
    .replace(/[^a-z0-9]/g, "");
}

function canonicalFamily(value: string | null | undefined): string {
  const raw = String(value || "")
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "");
  if (!raw) return "";
  if (SDXL_FAMILY_TOKENS.has(raw) || raw.startsWith("sdxl")) return "sdxl";
  if (raw.startsWith("anima")) return "anima";
  if (raw.startsWith("flux2")) return "flux2";
  if (raw.startsWith("krea2")) return "krea2";
  if (raw === "qwenimage" || raw === "qwenimage10") return "qwenimage";
  if (raw === "qwenimage21" || raw === "qwen21") return "qwenimage21";
  return normFamily(value);
}

/** True when an installed LoRA's base family matches the active checkpoint's family. */
export function loraMatchesFamily(
  loraFamily: string | null | undefined,
  checkpointFamily: string | null | undefined,
): boolean {
  const a = canonicalFamily(loraFamily);
  const b = canonicalFamily(checkpointFamily);
  return Boolean(a && b && a === b);
}

/** Fallback wildcard descriptor when only file paths/stems are available. */
export function wildcardItemFromRaw(fileOrStem: string): WildcardItem {
  const name =
    fileOrStem
      .replace(/^.*[\\/]/, "")
      .replace(/\.txt$/i, "")
      .trim() || fileOrStem;
  const lower = name.toLowerCase();
  let group = "General";
  let label = "";
  if (lower.startsWith("cp_")) {
    group = "Character";
    const raw = name.slice(3);
    label =
      raw.toLowerCase() === "character_full"
        ? "Full character"
        : raw
            .replace(/[_-]+/g, " ")
            .trim()
            .replace(/^./, (c) => c.toUpperCase());
  } else if (lower.startsWith("lovecraft_")) {
    group = "Lovecraft";
    const raw = name.slice("lovecraft_".length);
    label = raw
      .replace(/[_-]+/g, " ")
      .trim()
      .replace(/^./, (c) => c.toUpperCase());
  } else {
    label =
      WILDCARD_WORD_MAP[lower] ||
      name
        .replace(/[_-]+/g, " ")
        .trim()
        .replace(/^./, (c) => c.toUpperCase());
  }
  return {
    path: fileOrStem,
    name,
    token: `__${name}__`,
    label: label || name,
    group,
  };
}
