import type { SettingsPayload } from "@/components/settings/types";
import { formatSize } from "./formatSize.ts";

type Translate = (text: string, vars?: Record<string, string | number>) => string;

/** The document search models as list entries: name, download size, what each is good for. */
export function documentSearchOptions(
  settings: Pick<SettingsPayload, "rag_embedding_choices" | "rag_embedding_auto">,
  chosen: string,
  t: Translate,
) {
  const rows = settings.rag_embedding_choices ?? [];
  const auto = rows.find((row) => row.id === settings.rag_embedding_auto);
  const options = rows.map((row) => ({
    value: row.id,
    label: row.installed
      ? row.label
      : `${row.label} — ${t("Download ({size})", { size: formatSize(row.bytes ?? 0) })}`,
    detail: [t(row.note), row.installed && t("Installed"), row.licence].filter(Boolean).join(" · "),
  }));
  options.unshift({
    value: "Auto",
    label: t("Auto"),
    detail: auto ? t("Now: {name}", { name: auto.label }) : "",
  });
  if (!options.some((option) => option.value === chosen)) {
    // A file of the user's that is gone: Chat uses Auto until it is back.
    options.push({
      value: chosen,
      label: chosen.split(/[\\/]/).at(-1) ?? chosen,
      detail: t("Not found; Chat uses Auto"),
    });
  }
  return options;
}
