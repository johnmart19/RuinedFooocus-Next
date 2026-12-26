import type { ChatModelItem } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { catalogueTitle, fileTitle } from "@/lib/chatModelNames";

export interface CatalogueVariant {
  label: string;
  value: string;
  installed: boolean;
  vision?: boolean | null;
  category?: "chat" | "vision";
}

export interface CatalogueGroup {
  name: string;
  label: string;
  variants: CatalogueVariant[];
}

/** The chat model: the installed ones first, then those to download. */
export function ChatModelPicker({
  value,
  models,
  catalogue,
  loaded,
  onChange,
}: {
  value: string;
  models: ChatModelItem[];
  catalogue: CatalogueGroup[];
  /** The lists have arrived. */
  loaded: boolean;
  onChange: (model: string) => void;
}) {
  const { t } = useI18n();
  return (
    <RfSelect
      size="sm"
      ariaLabel={t("Local chat model")}
      menuWidth={352}
      value={value}
      onChange={onChange}
      placeholder={loaded ? t("Choose a model") : t("Loading...")}
      searchable
      options={[
        ...(loaded && models.length === 0 && catalogue.length === 0
          ? [{ value: "", label: t("No local GGUF chat models") }]
          : []),
        // An installed catalogue model is listed once, under Installed, with
        // its catalogue name.
        // Chat models first, then vision models: each group under one heading.
        ...[...models]
          .sort((x, y) => Number(x.category === "vision") - Number(y.category === "vision"))
          .map((m) => {
            const known = catalogue
              .flatMap((group) => group.variants.map((v) => ({ group, v })))
              .find(({ v }) => v.installed && v.value === m.path);
            return {
              value: m.name,
              ...(known
                ? catalogueTitle(known.group.label, known.v.label)
                : { label: fileTitle(m.name) }),
              // Vision models read pictures; they are listed apart from chat models.
              group:
                m.category === "vision" ? t("Installed vision models") : t("Installed local GGUF"),
            };
          }),
        ...catalogue
          .flatMap((group) => group.variants.map((v) => ({ group, v })))
          .sort((x, y) => Number(x.v.category === "vision") - Number(y.v.category === "vision"))
          .filter(({ v }) => !(v.installed && models.some((m) => m.path === v.value)))
          .map(({ group, v }) => ({
            value: v.value,
            ...catalogueTitle(group.label, v.label),
            group: v.category === "vision" ? t("Vision model catalogue") : t("Chat GGUF Catalogue"),
          })),
      ]}
      className="w-52 xl:w-72"
    />
  );
}
