import React, { useEffect, useRef, useState } from "react";
import { apiFetch } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import type { VoiceModel, VoicePrefs, VoiceStatus } from "@/lib/voicePrefs";

const gib = (bytes: number) => (bytes / 1024 ** 3).toFixed(bytes < 1024 ** 3 ? 2 : 1);

/** The voice panel: recognition model, main language, voice model and voice. A model
 * that is not installed downloads when picked (Models → Audio shows it too). */
export const VoiceSettings: React.FC<{
  status: VoiceStatus;
  prefs: VoicePrefs;
  onChange: (prefs: VoicePrefs) => void;
  onRefresh: () => Promise<VoiceStatus | null>;
}> = ({ status, prefs, onChange, onRefresh }) => {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const pushToast = useAppStore((s) => s.pushToast);
  const [downloading, setDownloading] = useState<string | null>(null);
  const timer = useRef(0);
  useEffect(() => () => window.clearTimeout(timer.current), []);

  let names: Intl.DisplayNames | null = null;
  try {
    names = new Intl.DisplayNames([locale, "en"], { type: "language" });
  } catch {
    names = null;
  }
  const languageName = (code: string) => names?.of(code) ?? code;

  const label = (model: VoiceModel) => {
    const facts = [
      model.auto_language
        ? t("finds the language")
        : t("{count} app languages", { count: model.app_languages.length }),
      t("{size} GB, ~{vram} GB VRAM", { size: gib(model.size_bytes), vram: gib(model.vram_bytes) }),
      ...(model.light ? [t("light, fast on CPU")] : []),
    ];
    return `${model.installed ? "" : t("Download") + ": "}${model.name} · ${facts.join(" · ")}`;
  };

  const set = (patch: Partial<VoicePrefs>) => onChange({ ...prefs, ...patch });

  const pick = async (task: "asr" | "tts", value: string) => {
    const model = status.models[task].find((m) => m.id === value);
    if (model && !model.installed) {
      try {
        await apiFetch(`/api/v1/audio-cpp/packages/${encodeURIComponent(model.id)}/install`, {
          method: "POST",
        });
        setDownloading(model.name);
        pushToast(
          "info",
          t("Downloading {name}. Follow it under Downloads.", { name: model.name }),
        );
        // Checked every few seconds until the status lists it as installed.
        const poll = async () => {
          const fresh = await onRefresh();
          const ready = fresh
            ? [...fresh.models.asr, ...fresh.models.tts].some(
                (m) => m.id === model.id && m.installed,
              )
            : false;
          if (ready) {
            setDownloading(null);
            pushToast("success", t("{name} is ready.", { name: model.name }));
          } else {
            timer.current = window.setTimeout(poll, 4000);
          }
        };
        timer.current = window.setTimeout(poll, 4000);
      } catch (error) {
        pushToast("error", error instanceof Error ? error.message : t("Failed"));
        return;
      }
    }
    set(task === "asr" ? { asr: value } : { tts: value, voice: "female" });
  };

  const asr = status.models.asr.find((m) => m.id === prefs.asr);
  const tts = status.models.tts.find((m) => m.id === prefs.tts);
  const autoAsr = status.models.asr.find((m) => m.installed);
  const row = "space-y-1";
  const note = "text-[0.6875rem] text-[var(--rf-text-dim)] leading-snug";

  return (
    <div className="grid gap-3 sm:grid-cols-2 text-xs">
      <div className={row}>
        <div className="font-medium">{t("Speech recognition")}</div>
        <RfSelect
          size="sm"
          ariaLabel={t("Speech recognition")}
          value={prefs.asr}
          onChange={(value) => void pick("asr", value)}
          options={[
            { value: "Auto", label: t("Auto: finds the language on the GPU, light model on CPU") },
            ...status.models.asr.map((m) => ({ value: m.id, label: label(m) })),
          ]}
        />
        <div className={note}>{(asr ?? autoAsr)?.description}</div>
      </div>
      <div className={row}>
        <div className="font-medium">{t("Spoken language")}</div>
        <RfSelect
          size="sm"
          ariaLabel={t("Spoken language")}
          value={prefs.language}
          onChange={(value) => set({ language: value })}
          options={[
            { value: "auto", label: t("Auto: any language, several in one message") },
            ...status.languages.map((code) => ({ value: code, label: languageName(code) })),
          ]}
        />
        <div className={note}>
          {prefs.language === "auto"
            ? t(
                "Speak any language or mix them; a model that cannot find the language uses the app's.",
              )
            : t("Speech is recognised as {language}; replies read words with no clue in it.", {
                language: languageName(prefs.language),
              })}
        </div>
      </div>
      <div className={row}>
        <div className="font-medium">{t("Voice model")}</div>
        <RfSelect
          size="sm"
          ariaLabel={t("Voice model")}
          value={prefs.tts}
          onChange={(value) => void pick("tts", value)}
          options={[
            { value: "Auto", label: t("Auto: the best installed voice for each language") },
            ...status.models.tts.map((m) => ({ value: m.id, label: label(m) })),
          ]}
        />
        <div className={note}>
          {tts
            ? `${tts.description} ${t("Speaks: {languages}", {
                languages: tts.app_languages.map(languageName).join(", "),
              })}`
            : t("Each language of a reply is read by an installed model that speaks it.")}
        </div>
      </div>
      <div className={row}>
        <div className="font-medium">{t("Voice")}</div>
        <RfSelect
          size="sm"
          ariaLabel={t("Voice")}
          value={prefs.voice}
          onChange={(value) => set({ voice: value })}
          searchable={(tts?.voices.length ?? 0) > 12}
          options={[
            { value: "female", label: t("Female") },
            { value: "male", label: t("Male") },
            ...(tts?.voices ?? []).map((voice) => ({ value: voice, label: voice })),
          ]}
        />
        <div className={note}>
          {t("Female or male picks a voice of each language; a named voice is that model's own.")}
        </div>
      </div>
      {downloading && (
        <div className={`${note} sm:col-span-2`}>
          {t("Downloading {name}…", { name: downloading })}
        </div>
      )}
    </div>
  );
};
