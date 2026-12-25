import { RfSelect } from "@/components/RfSelect";
import { SettingGroup, SettingRow, SettingToggle } from "@/components/settings/SettingRow";
import type { SettingsPayload, UpdateSettings } from "@/components/settings/types";
import { useI18n } from "@/i18n/useI18n";
import { documentSearchOptions } from "@/lib/documentSearch";
import { useAppStore } from "@/stores/useAppStore";

/** Settings > Hardware & Runtime > Chat: the model that finds passages in documents. */
export function DocumentSearchSettings({
  settings,
  update,
}: {
  settings: SettingsPayload;
  update: UpdateSettings;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const chosen = String(settings.values.rag_embedding_model ?? "Auto");
  const options = documentSearchOptions(settings, chosen, t);

  const choose = async (value: string) => {
    if (value === chosen) return;
    await update({ rag_embedding_model: value });
    pushToast("info", t("Chat reads your documents again with this model at your next question."));
  };

  return (
    <SettingGroup
      title={t("Documents and RAG")}
      description={t("How Chat finds the passages of a long document that answer your question.")}
    >
      <SettingRow
        label={t("Embedding model")}
        hint={t(
          "Auto takes the best one you have that is quick on any PC, else it downloads EmbeddingGemma 2 when you first need it. Embedding GGUF files of your own in the chat models folder are listed too.",
        )}
        field="rag_embedding_model"
      >
        <RfSelect
          size="sm"
          ariaLabel={t("Embedding model")}
          value={chosen}
          onChange={(value) => void choose(value)}
          options={options}
          menuWidth={320}
          className="w-full"
        />
      </SettingRow>
      <SettingToggle
        label={t("Search documents on the processor only")}
        hint={t(
          "Off: the graphics card reads the document when it has memory to spare. A loaded chat or image model stays where it is either way.",
        )}
        field="rag_embedding_device"
        checked={settings.values.rag_embedding_device === "CPU"}
        onChange={(on) => void update({ rag_embedding_device: on ? "CPU" : "Auto" })}
      />
    </SettingGroup>
  );
}
