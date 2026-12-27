import { apiFetch } from "@/api/client";
import { ask } from "@/lib/ask";
import { formatSize } from "@/lib/formatSize";

type Translate = (text: string, vars?: Record<string, string | number>) => string;
type Toast = (kind: "success" | "error", text: string) => void;

export interface RemovedFile {
  from: string;
  bytes: number;
}

interface Row {
  name: string;
  bytes: number;
  /** Why it cannot go. */
  blocked: string[];
  parts_left_unused: string[];
}

// Backend reasons with a value inside: matched here, translated as templates.
const REASON_TEMPLATES: Array<[RegExp, string]> = [
  [/^Not used: RF loads the copy in (?<folder>.+)$/, "Not used: RF loads the copy in {folder}"],
  [/^No installed (?<family>.+) model runs it$/, "No installed {family} model runs it"],
  [/^Used by (?<names>.+)$/, "Used by {names}"],
  [/^Its model is missing parts: (?<names>.+)$/, "Its model is missing parts: {names}"],
  [
    /^Made for (?<family>.+), a model type RF has no workflow for$/,
    "Made for {family}, a model type RF has no workflow for",
  ],
  [/^Could not read the file: (?<error>.+)$/, "Could not read the file: {error}"],
  [/^Could not move it: (?<error>.+)$/, "Could not move it: {error}"],
  [/^Could not delete it: (?<error>.+)$/, "Could not delete it: {error}"],
  [
    /^a GGUF file of architecture (?<architecture>\S+) RF can't place$/,
    "a GGUF file of architecture {architecture} RF can't place",
  ],
  [/^its header can't be read \((?<error>.+)\)$/, "its header can't be read ({error})"],
];

/** A backend reason in the UI language, as a sentence. */
export const reasonText = (t: Translate, reason: string) => {
  let text = t(reason);
  for (const [pattern, template] of REASON_TEMPLATES) {
    const match = pattern.exec(reason);
    if (match?.groups) {
      text = t(template, match.groups);
      break;
    }
  }
  return text.charAt(0).toUpperCase() + text.slice(1);
};

export function sayDeleted(deleted: RemovedFile[], t: Translate, toast: Toast) {
  const size = formatSize(deleted.reduce((sum, row) => sum + row.bytes, 0));
  toast(
    "success",
    deleted.length === 1
      ? t("Deleted 1 file: {size} freed.", { size })
      : t("Deleted {count} files: {size} freed.", { count: deleted.length, size }),
  );
}

/** Removes model files: one question with the files, what cannot go and what it leaves behind;
 * then they are deleted, or set aside so that Restore can put them back. False when nothing
 * was removed. */
export async function removeModelFiles(paths: string[], t: Translate, toast: Toast) {
  const cleanup = "/api/v1/models/library/cleanup";
  const check = await apiFetch<{ rows: Row[]; reclaimable_bytes: number }>(`${cleanup}/preview`, {
    method: "POST",
    body: JSON.stringify({ paths }),
  });
  const free = check.rows.filter((row) => !row.blocked.length).length;
  const how = await ask({
    title: !free
      ? t("These files cannot be removed")
      : free === 1
        ? t("Remove 1 file?")
        : t("Remove {count} files?", { count: free }),
    text: free
      ? `${t("Delete now frees {size} at once and cannot be undone.", {
          size: formatSize(check.reclaimable_bytes),
        })}\n${t("Set aside lets you put the files back later, but they keep taking up space.")}`
      : undefined,
    items: check.rows.map((row) => ({
      name: row.name,
      detail: formatSize(row.bytes),
      problem: row.blocked.map((reason) => reasonText(t, reason)).join(" "),
      note: row.parts_left_unused.length
        ? t("Its parts stay and become unused: {names}", {
            names: row.parts_left_unused.join(", "),
          })
        : undefined,
    })),
    actions: free
      ? [
          { value: "aside", label: t("Set aside"), tone: "secondary" },
          { value: "delete", label: t("Delete now"), tone: "danger" },
        ]
      : [],
  });
  if (!how) return false;
  const {
    deleted = [],
    moved = [],
    rows,
  } = await apiFetch<{ moved?: RemovedFile[]; deleted?: RemovedFile[]; rows: Row[] }>(cleanup, {
    method: "POST",
    body: JSON.stringify({ paths, permanent: how === "delete" }),
  });
  if (deleted.length) sayDeleted(deleted, t, toast);
  if (moved.length)
    toast(
      "success",
      moved.length === 1
        ? t("Set 1 file aside.")
        : t("Set {count} files aside.", { count: moved.length }),
    );
  // Those that turned out to be in use only now.
  rows.forEach((row, index) => {
    if (row.blocked.length > (check.rows[index]?.blocked.length ?? 0))
      toast("error", `${row.name}: ${reasonText(t, row.blocked.at(-1) ?? "")}`);
  });
  return deleted.length + moved.length > 0;
}
